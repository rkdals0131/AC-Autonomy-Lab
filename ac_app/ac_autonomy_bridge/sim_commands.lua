-- Sim-command executor for the unattended experiment runner (Local\AC_Autonomy_SimCmd).
--
-- The host (ac_relay) writes one request at a time into the request section; this module executes it
-- and writes the outcome into the ack section, together with a capability probe refreshed ~1 Hz.
-- Nothing here is assumed to work: every CSP function is looked up defensively, every call is pcall'd,
-- and the effect is verified over the following frames before reporting OK. Results:
--   OK            executed and verified
--   NOT_AVAILABLE function missing / not allowed in this session / returned false
--   ERROR         a call raised an error (message holds the text)
--   NOT_VERIFIED  calls returned but the effect was not observed in time
--   REJECTED      not executed (paused, replay, stale request, unknown command)
-- Verified against extension/internal/lua-sdk/ac_apps/lib.lua (CSP 0.2.11):
--   physics.setCarPosition(carIndex, pos, dir), physics.setCarVelocity(carIndex, velocity),
--   physics.resetCarState(carIndex, fuelMult?), physics.allowed() -> boolean,
--   ac.resetCar(), ac.isCarResetAllowed() -> boolean, ac.tryToRestartSession() -> boolean,
--   ac.tryToTeleportToPits() -> boolean, ac.onCarJumped(carIndex, cb), ac.onSessionStart(cb),
--   ac.restartAssettoCorsa(raceIni) (probed only, never called),
--   physics.setWheelAngularVelocity(carIndex, wheels, angularVelocity).
-- Velocity (request extension, Local\AC_Autonomy_SimCmdExt, read only for a request flagged with it): the car-body
-- velocity in the car's base_link axes. TELEPORT gives it after the reset at the target heading (and spins the
-- wheels up to roll with it); SET_VELOCITY sets it once where the car is and keeps the drive override armed (a
-- velocity kick while driving). CSP has no car angular-velocity setter, so the yaw rate is never set.

local ffi = require('ffi')
local bit = require('bit')
local ipc = require('ipc_defs')

local M = {}

local STALE_REQUEST_MS = 2000
local MIN_VERIFY_MS = 200
local MAX_VERIFY_MS = 30000
local VERIFY_STABLE_FRAMES = 3
local HOLD_VELOCITY_FRAMES = 3
local JUMP_MOVE_THRESHOLD_M = 0.5
local PROBE_PERIOD_S = 1.0

local mm = nil
local mmExt = nil
local ctx = nil
local ackSeq = 0
local dirty = true
local lastProbeTime = -1e9

local capabilityMask = 0
local physicsAllowed = -1
local resetAllowed = -1
local jumpHookOk = false
local sessionHookOk = false
local jumpCount = 0
local sessionStartCount = 0

local receivedId = 0
local active = nil
local last = {
  id = 0, command = 0, result = 0, api = 0, frames = 0,
  pos = nil, posErr = 0.0, yawErr = 0.0, elapsedMs = 0.0, message = '',
}

-- CSP globals are handed in by the main script (where they are known to be reachable) through the
-- init context instead of being looked up from this module. nil = not available.
local AC = nil
local PHYSICS = nil
local VEC3 = nil

local function libAc()
  if type(AC) == 'table' then return AC end
  return nil
end

local function libPhysics()
  if type(PHYSICS) == 'table' then return PHYSICS end
  return nil
end

local function hasFn(t, name)
  if t == nil then return false end
  local ok, res = pcall(function() return type(t[name]) == 'function' end)
  return ok and res == true
end

local function shortErr(err)
  local s = tostring(err or '')
  s = s:gsub('[\r\n]+', ' ')
  if #s > 80 then s = s:sub(1, 80) end
  return s
end

local function writeCString(dst, maxLen, str)
  if not str then str = '' end
  local len = math.min(#str, maxLen - 1)
  ffi.fill(dst, maxLen, 0)
  if len > 0 then
    ffi.copy(dst, str, len)
  end
end

-- Horizontal heading of an AC-world vector (X=East, Z=South) in radians.
local function headingOf(v)
  return math.atan2(-v.z, v.x)
end

local function wrapPi(a)
  while a > math.pi do a = a - 2 * math.pi end
  while a < -math.pi do a = a + 2 * math.pi end
  return a
end

local function probe()
  local P = libPhysics()
  local A = libAc()
  local mask = 0
  if hasFn(P, 'setCarPosition') then mask = bit.bor(mask, ipc.SIMAPI_SET_CAR_POSITION) end
  if hasFn(P, 'setCarVelocity') then mask = bit.bor(mask, ipc.SIMAPI_SET_CAR_VELOCITY) end
  if hasFn(P, 'resetCarState') then mask = bit.bor(mask, ipc.SIMAPI_RESET_CAR_STATE) end
  if hasFn(A, 'resetCar') then mask = bit.bor(mask, ipc.SIMAPI_RESET_CAR) end
  if hasFn(A, 'tryToRestartSession') then mask = bit.bor(mask, ipc.SIMAPI_TRY_TO_RESTART_SESSION) end
  if hasFn(A, 'tryToTeleportToPits') then mask = bit.bor(mask, ipc.SIMAPI_TRY_TO_TELEPORT_TO_PITS) end
  if hasFn(A, 'restartAssettoCorsa') then mask = bit.bor(mask, ipc.SIMAPI_RESTART_ASSETTO_CORSA) end
  if jumpHookOk then mask = bit.bor(mask, ipc.SIMAPI_ON_CAR_JUMPED) end
  if mmExt then mask = bit.bor(mask, ipc.SIMAPI_REQUEST_EXTENSION) end
  if sessionHookOk then mask = bit.bor(mask, ipc.SIMAPI_ON_SESSION_START) end

  local pa = -1
  if hasFn(P, 'allowed') then
    mask = bit.bor(mask, ipc.SIMAPI_PHYSICS_ALLOWED)
    local ok, r = pcall(P.allowed)
    if ok then pa = r and 1 or 0 end
  end
  local ra = -1
  if hasFn(A, 'isCarResetAllowed') then
    mask = bit.bor(mask, ipc.SIMAPI_IS_CAR_RESET_ALLOWED)
    local ok, r = pcall(A.isCarResetAllowed)
    if ok then ra = r and 1 or 0 end
  end

  if mask ~= capabilityMask or pa ~= physicsAllowed or ra ~= resetAllowed then
    capabilityMask = mask
    physicsAllowed = pa
    resetAllowed = ra
  end
  dirty = true -- periodic heartbeat write even when nothing changed
end

local function writeAck()
  if not mm then return end
  ackSeq = ackSeq + 1
  mm.ack_seq_begin = ackSeq
  AC.memoryBarrier()

  mm.ack_magic = ipc.MAGIC_SIMCMD_ACK
  mm.ack_abi_version = ipc.SIMCMD_ABI_VERSION
  mm.producer_pid = ctx.producerPid or 0
  mm.capability_mask = capabilityMask
  mm.session_id = ctx.sessionId or 0
  mm.heartbeat_qpc_ns = ctx.nowQpcNs()
  mm.physics_allowed = physicsAllowed
  mm.reset_allowed = resetAllowed
  mm.received_command_id = receivedId
  mm.acked_command_id = last.id
  mm.acked_command = last.command
  mm.result = last.result
  mm.api_used_mask = last.api
  mm.frames_waited = last.frames
  local p = last.pos
  mm.final_pos_ac[0] = p and p.x or 0
  mm.final_pos_ac[1] = p and p.y or 0
  mm.final_pos_ac[2] = p and p.z or 0
  mm.pos_error_m = last.posErr
  mm.yaw_error_deg = last.yawErr
  mm.elapsed_ms = last.elapsedMs
  mm.ack_reserved = 0
  writeCString(mm.message, ipc.SIMCMD_MESSAGE_LEN, last.message)

  AC.memoryBarrier()
  ackSeq = ackSeq + 1
  mm.ack_seq_end = ackSeq
  AC.memoryBarrier()
  mm.ack_seq_begin = ackSeq
  dirty = false
end

local function readRequest()
  if mm.req_magic ~= ipc.MAGIC_SIMCMD_REQUEST or mm.req_abi_version ~= ipc.SIMCMD_ABI_VERSION then
    return nil
  end
  local s1 = tonumber(mm.req_seq_begin)
  AC.memoryBarrier()
  if s1 == 0 or (s1 % 2) == 1 then return nil end
  local r = {
    id = tonumber(mm.command_id) or 0,
    sentQpc = tonumber(mm.sent_qpc_ns) or 0,
    reqFlags = tonumber(mm.req_flags) or 0,
    command = tonumber(mm.command) or 0,
    pos = VEC3(mm.target_pos_ac[0], mm.target_pos_ac[1], mm.target_pos_ac[2]),
    dir = VEC3(mm.target_dir_ac[0], mm.target_dir_ac[1], mm.target_dir_ac[2]),
    posTol = tonumber(mm.pos_tolerance_m) or 1.0,
    yawTolDeg = tonumber(mm.yaw_tolerance_deg) or 10.0,
    verifyMs = tonumber(mm.verify_timeout_ms) or 1500,
    fuelMult = tonumber(mm.fuel_mult) or 0.0,
  }
  AC.memoryBarrier()
  local s2 = tonumber(mm.req_seq_end)
  local s3 = tonumber(mm.req_seq_begin)
  if s1 ~= s2 or s1 ~= s3 then return nil end
  r.hasExt = bit.band(r.reqFlags, ipc.SIMREQ_FLAG_EXTENSION) ~= 0
  if r.posTol <= 0 then r.posTol = 1.0 end
  if r.yawTolDeg <= 0 then r.yawTolDeg = 10.0 end
  r.verifyMs = math.min(math.max(r.verifyMs, MIN_VERIFY_MS), MAX_VERIFY_MS)
  return r
end

-- The extension block of request id (written by the host before the request): {vx, vy} or nil, message.
local function readExtension(id)
  if not mmExt then return nil, 'request extension mapping unavailable' end
  for _ = 1, 4 do
    local s1 = tonumber(mmExt.seq_begin)
    AC.memoryBarrier()
    if s1 ~= 0 and (s1 % 2) == 0 then
      local magic, abi = mmExt.magic, mmExt.abi_version
      local cid = tonumber(mmExt.command_id) or 0
      local flags = tonumber(mmExt.ext_flags) or 0
      local vx, vy = tonumber(mmExt.velocity_base[0]) or 0, tonumber(mmExt.velocity_base[1]) or 0
      AC.memoryBarrier()
      if s1 == tonumber(mmExt.seq_end) and s1 == tonumber(mmExt.seq_begin) then
        if magic ~= ipc.MAGIC_SIMCMD_EXT or abi ~= ipc.SIMCMD_EXT_ABI_VERSION then return nil, 'bad extension block' end
        if cid ~= id then return nil, 'extension block is for another command' end
        if bit.band(flags, ipc.SIMEXT_FLAG_VELOCITY) == 0 then return nil, 'extension without velocity' end
        if vx ~= vx or vy ~= vy or math.abs(vx) > 100 or math.abs(vy) > 100 then return nil, 'bad extension velocity' end
        return { vx = vx, vy = vy }, nil
      end
    end
  end
  return nil, 'extension block not readable'
end

-- AC-world velocity of base_link-frame (vx forward, vy left) at the horizontal heading `fwd` (AC world:
-- X=East, Y=Up, Z=South; left of (fx, 0, fz) is (fz, 0, -fx)), plus a vertical component vUp.
local function worldVelocity(fwd, vx, vy, vUp)
  local f = VEC3(fwd.x, 0, fwd.z)
  if f:length() < 1e-6 then return nil end
  f:normalize()
  return VEC3(f.x * vx + f.z * vy, vUp or 0, f.z * vx - f.x * vy)
end

-- Horizontal error between the car's velocity and v (m/s).
local function velocityError(v)
  local cv = ctx.car.velocity
  local dx, dz = cv.x - v.x, cv.z - v.z
  return math.sqrt(dx * dx + dz * dz)
end

-- The car's velocity in its own base_link axes (forward, left), for the result message.
local function velocityBase()
  local car = ctx.car
  local f = VEC3(car.look.x, 0, car.look.z)
  if f:length() < 1e-6 then return 0, 0 end
  f:normalize()
  local v = car.velocity
  return v.x * f.x + v.z * f.z, v.x * f.z - v.z * f.x
end

local function finish(req, result, api, message, frames, elapsedMs, posErr, yawErr)
  local car = ctx.car
  last.id = req.id
  last.command = req.command
  last.result = result
  last.api = api or 0
  last.frames = frames or 0
  last.pos = car and car.position:clone() or nil
  last.posErr = posErr or 0.0
  last.yawErr = yawErr or 0.0
  last.elapsedMs = elapsedMs or 0.0
  last.message = message or ''
  active = nil
  dirty = true
  pcall(AC.log, string.format('[ac_autonomy_bridge] sim command %d cmd=%d result=%d api=%d %s',
    req.id, req.command, result, last.api, last.message))
end

-- Spin all wheels up to roll at forward speed vx (after a reset they stand still: a car given a velocity would
-- start on locked wheels).
local function rollWheels(vx)
  local P = libPhysics()
  local car = ctx.car
  if not hasFn(P, 'setWheelAngularVelocity') or not car.wheels then return false end
  local w = car.wheels
  local r = 0.25 * (w[0].tyreRadius + w[1].tyreRadius + w[2].tyreRadius + w[3].tyreRadius)
  if not (r > 0.05) then return false end
  local okW = pcall(P.setWheelAngularVelocity, 0, (AC.Wheel and AC.Wheel.All) or 60, vx / r)
  return okW
end

-- TELEPORT: setCarPosition, then setCarVelocity (0, or the extension's at the target heading) and
-- resetCarState; verified by position/heading (a moving car against the target advanced by its velocity).
local function startTeleport(req)
  local P = libPhysics()
  if not hasFn(P, 'setCarPosition') then
    return finish(req, ipc.SIMRES_NOT_AVAILABLE, 0, 'physics.setCarPosition missing')
  end
  local dir = VEC3(req.dir.x, 0, req.dir.z)
  if dir:length() < 1e-6 then
    return finish(req, ipc.SIMRES_REJECTED, 0, 'zero target direction')
  end
  dir:normalize()
  local vel = VEC3(0, 0, 0)
  if req.vel then
    if not hasFn(P, 'setCarVelocity') then
      return finish(req, ipc.SIMRES_NOT_AVAILABLE, 0, 'physics.setCarVelocity missing (velocity teleport)')
    end
    vel = worldVelocity(dir, req.vel.vx, req.vel.vy, 0)
  end

  local api = ipc.SIMAPI_SET_CAR_POSITION
  -- Verified in-game (CSP 0.2.11): the car ends up facing opposite to the `dir` given to
  -- setCarPosition, so pass the reversed vector. Verification below still uses the intended dir.
  local ok, err = pcall(P.setCarPosition, 0, req.pos, VEC3(-dir.x, 0, -dir.z))
  if not ok then
    return finish(req, ipc.SIMRES_ERROR, api, 'setCarPosition: ' .. shortErr(err))
  end
  local notes = ''
  if hasFn(P, 'setCarVelocity') then
    api = bit.bor(api, ipc.SIMAPI_SET_CAR_VELOCITY)
    local okV, errV = pcall(P.setCarVelocity, 0, VEC3(0, 0, 0))
    if not okV then notes = notes .. 'setCarVelocity: ' .. shortErr(errV) .. '; ' end
  else
    notes = notes .. 'setCarVelocity missing; '
  end
  -- The velocity goes in after the reset (below and on the next frames), so the reset cannot clear it.
  if hasFn(P, 'resetCarState') then
    api = bit.bor(api, ipc.SIMAPI_RESET_CAR_STATE)
    local okR, errR
    if req.fuelMult > 0 then
      okR, errR = pcall(P.resetCarState, 0, req.fuelMult)
    else
      okR, errR = pcall(P.resetCarState, 0)
    end
    if not okR then notes = notes .. 'resetCarState: ' .. shortErr(errR) .. '; ' end
  else
    notes = notes .. 'resetCarState missing; '
  end
  local moving = req.vel ~= nil and (req.vel.vx ~= 0 or req.vel.vy ~= 0)
  if moving then
    local okV, errV = pcall(P.setCarVelocity, 0, vel)
    if not okV then return finish(req, ipc.SIMRES_ERROR, api, 'setCarVelocity: ' .. shortErr(errV)) end
    if not rollWheels(req.vel.vx) then notes = notes .. 'wheels not spun up; ' end
  end
  active = {
    req = req, kind = 'teleport', api = api, frames = 0, stable = 0, elapsedMs = 0.0,
    wallStart = os.preciseClock(), dir = dir, notes = notes, vel = vel, moving = moving,
  }
end

-- SET_VELOCITY: setCarVelocity once where the car is, at its current heading (vertical velocity kept); the
-- drive override stays armed. Verified on the next frame against the commanded world velocity.
local function startSetVelocity(req)
  local P = libPhysics()
  if not hasFn(P, 'setCarVelocity') then
    return finish(req, ipc.SIMRES_NOT_AVAILABLE, 0, 'physics.setCarVelocity missing')
  end
  local car = ctx.car
  local vel = worldVelocity(car.look, req.vel.vx, req.vel.vy, car.velocity.y)
  if not vel then return finish(req, ipc.SIMRES_REJECTED, 0, 'car heading undefined') end
  local api = ipc.SIMAPI_SET_CAR_VELOCITY
  local okV, errV = pcall(P.setCarVelocity, 0, vel)
  if not okV then return finish(req, ipc.SIMRES_ERROR, api, 'setCarVelocity: ' .. shortErr(errV)) end
  active = {
    req = req, kind = 'velocity', api = api, frames = 0, stable = 0, elapsedMs = 0.0,
    wallStart = os.preciseClock(), vel = vel,
  }
end

-- RESET_TO_TRACK / TELEPORT_TO_PITS / RESTART_SESSION: verified by onCarJumped/onSessionStart or movement.
local function startJumpCommand(req, fnName, apiBit, checkResetAllowed)
  local A = libAc()
  if not hasFn(A, fnName) then
    return finish(req, ipc.SIMRES_NOT_AVAILABLE, 0, 'ac.' .. fnName .. ' missing')
  end
  local api = 0
  if checkResetAllowed and hasFn(A, 'isCarResetAllowed') then
    api = bit.bor(api, ipc.SIMAPI_IS_CAR_RESET_ALLOWED)
    local okA, allowed = pcall(A.isCarResetAllowed)
    if okA and allowed == false then
      return finish(req, ipc.SIMRES_NOT_AVAILABLE, api, 'ac.isCarResetAllowed()=false')
    end
  end
  local car = ctx.car
  local startPos = car.position:clone()
  local jumps0 = jumpCount
  local sessions0 = sessionStartCount
  api = bit.bor(api, apiBit)
  local ok, ret = pcall(A[fnName])
  if not ok then
    return finish(req, ipc.SIMRES_ERROR, api, 'ac.' .. fnName .. ': ' .. shortErr(ret))
  end
  -- ac.resetCar() returns nothing; tryToRestartSession/tryToTeleportToPits return a boolean.
  if ret == false then
    return finish(req, ipc.SIMRES_NOT_AVAILABLE, api, 'ac.' .. fnName .. '() returned false')
  end
  active = {
    req = req, kind = 'jump', api = api, frames = 0, stable = 0, elapsedMs = 0.0,
    wallStart = os.preciseClock(), startPos = startPos, jumps0 = jumps0, sessions0 = sessions0,
    fnName = fnName,
  }
end

local function startCommand(req)
  receivedId = req.id
  dirty = true
  local sim = ctx.sim
  -- The relay stamps sent_qpc_ns in our clock (ctx.nowQpcNs) and flags it; an unflagged stamp is host
  -- QPC, comparable only when QPC works here (it does not in CSP). A stamp far in the future was made
  -- for another clock origin: stale.
  local stampOwnClock = bit.band(req.reqFlags or 0, ipc.SIMREQ_FLAG_STAMP_PRODUCER_CLOCK) ~= 0
  if req.sentQpc > 0 and (stampOwnClock or ctx.qpcAvailable()) then
    local ageMs = (ctx.nowQpcNs() - req.sentQpc) * 1e-6
    if ageMs < -50 then ageMs = 1e9 end -- finite: formatted with %d below
    if ageMs > STALE_REQUEST_MS then
      return finish(req, ipc.SIMRES_REJECTED, 0, string.format('stale request (%d ms old)', math.floor(ageMs)))
    end
  end
  if sim.isPaused then return finish(req, ipc.SIMRES_REJECTED, 0, 'game paused') end
  if sim.isReplayActive then return finish(req, ipc.SIMRES_REJECTED, 0, 'replay active') end
  if req.command < ipc.SIMCMD_TELEPORT or req.command > ipc.SIMCMD_SET_VELOCITY then
    return finish(req, ipc.SIMRES_REJECTED, 0, 'unknown command ' .. tostring(req.command))
  end
  if req.hasExt then
    local v, why = readExtension(req.id)
    if not v then return finish(req, ipc.SIMRES_REJECTED, 0, why) end
    req.vel = v
  end
  if req.command == ipc.SIMCMD_SET_VELOCITY then
    -- a kick while driving: no reset, the drive override is not touched
    if not req.vel then return finish(req, ipc.SIMRES_REJECTED, 0, 'SET_VELOCITY without a velocity') end
    return startSetVelocity(req)
  end

  -- Release the drive override for the duration of the reset; the main script latches the epoch
  -- that was streaming, so driving resumes only after a fresh arm.
  pcall(ctx.onCommandStart)

  if req.command == ipc.SIMCMD_TELEPORT then
    startTeleport(req)
  elseif req.command == ipc.SIMCMD_RESET_TO_TRACK then
    startJumpCommand(req, 'resetCar', ipc.SIMAPI_RESET_CAR, true)
  elseif req.command == ipc.SIMCMD_RESTART_SESSION then
    startJumpCommand(req, 'tryToRestartSession', ipc.SIMAPI_TRY_TO_RESTART_SESSION, false)
  else
    startJumpCommand(req, 'tryToTeleportToPits', ipc.SIMAPI_TRY_TO_TELEPORT_TO_PITS, false)
  end
end

local function stepActive(dt)
  local a = active
  local req = a.req
  local car = ctx.car
  a.frames = a.frames + 1
  if not ctx.sim.isPaused then
    a.elapsedMs = a.elapsedMs + (dt or 0) * 1000.0
  end
  -- Hard wall-clock cap in case dt is not advancing (e.g. long pause).
  local wallMs = (os.preciseClock() - a.wallStart) * 1000.0
  local timedOut = a.elapsedMs >= req.verifyMs or wallMs >= req.verifyMs * 4 + 5000

  if a.kind == 'velocity' then
    local vErr = velocityError(a.vel)
    local vb, vl = velocityBase()
    local tol = math.max(0.5, 0.1 * math.sqrt(a.vel.x * a.vel.x + a.vel.z * a.vel.z))
    if vErr <= tol then
      return finish(req, ipc.SIMRES_OK, a.api, string.format('verified: v_base (%.2f, %.2f) err %.2f m/s', vb, vl,
        vErr), a.frames, a.elapsedMs)
    end
    if timedOut or a.frames >= 10 then
      return finish(req, ipc.SIMRES_NOT_VERIFIED, a.api, string.format('velocity not reached: v_base (%.2f, %.2f) err %.2f m/s',
        vb, vl, vErr), a.frames, a.elapsedMs)
    end
    return
  end

  if a.kind == 'teleport' then
    local P = libPhysics()
    if a.frames <= HOLD_VELOCITY_FRAMES and hasFn(P, 'setCarVelocity') then
      pcall(P.setCarVelocity, 0, a.vel)
      if a.moving then rollWheels(req.vel.vx) end
    end
    -- a moving car: the target advanced by its velocity over the time since the teleport
    local t = a.elapsedMs * 1e-3
    local pos = car.position
    local dx = pos.x - (req.pos.x + a.vel.x * t)
    local dz = pos.z - (req.pos.z + a.vel.z * t)
    local posErr = math.sqrt(dx * dx + dz * dz)
    local yawErr = math.abs(math.deg(wrapPi(headingOf(car.look) - headingOf(a.dir))))
    local vErr = a.moving and velocityError(a.vel) or 0
    local vOk = not a.moving or vErr <= math.max(0.5, 0.1 * math.sqrt(a.vel.x * a.vel.x + a.vel.z * a.vel.z))
    if posErr <= req.posTol and yawErr <= req.yawTolDeg and vOk then
      a.stable = a.stable + 1
    else
      a.stable = 0
    end
    if a.stable >= VERIFY_STABLE_FRAMES then
      local what = 'verified'
      if a.moving then
        local vb, vl = velocityBase()
        what = string.format('verified: v_base (%.2f, %.2f)', vb, vl)
      end
      return finish(req, ipc.SIMRES_OK, a.api, a.notes .. what, a.frames, a.elapsedMs, posErr, yawErr)
    end
    if timedOut then
      local msg = string.format('%starget not reached (%.2f m, %.1f deg)', a.notes, posErr, yawErr)
      local result = ipc.SIMRES_NOT_VERIFIED
      if physicsAllowed == 0 then
        result = ipc.SIMRES_NOT_AVAILABLE
        msg = 'physics.allowed()=false; ' .. msg
      end
      return finish(req, result, a.api, msg, a.frames, a.elapsedMs, posErr, yawErr)
    end
    return
  end

  -- 'jump' commands
  local jumped = jumpCount > a.jumps0
  local restarted = sessionStartCount > a.sessions0
  local moved = car.position:distance(a.startPos) > JUMP_MOVE_THRESHOLD_M
  if jumped or restarted or moved then
    a.stable = a.stable + 1
  end
  if a.stable >= VERIFY_STABLE_FRAMES then
    local how = jumped and 'onCarJumped' or (restarted and 'onSessionStart' or 'position changed')
    return finish(req, ipc.SIMRES_OK, a.api, 'verified via ' .. how, a.frames, a.elapsedMs)
  end
  if timedOut then
    return finish(req, ipc.SIMRES_NOT_VERIFIED, a.api,
      'ac.' .. a.fnName .. '() returned but no jump/session event and the car did not move',
      a.frames, a.elapsedMs)
  end
end

-- context: { ac, physics, vec3, car, sim, producerPid, sessionId, nowQpcNs(), qpcAvailable(),
--            onCommandStart() }
function M.init(context)
  ctx = context
  AC = context.ac
  PHYSICS = context.physics
  VEC3 = context.vec3
  if type(AC) ~= 'table' or VEC3 == nil then
    mm = nil
    return false
  end
  local okMm, res = pcall(AC.writeMemoryMappedFile, ipc.SHM_SIMCMD_NAME, ipc.SIMCMD_LAYOUT, true)
  if not okMm or res == nil then
    mm = nil
    pcall(AC.warn, '[ac_autonomy_bridge] sim-command channel unavailable: ' .. shortErr(res))
    return false
  end
  mm = res
  -- The request extension (velocity): optional; without it velocity requests are refused by the host
  -- (the capability bit stays clear) and plain requests work as before.
  local okExt, resExt = pcall(AC.writeMemoryMappedFile, ipc.SHM_SIMCMD_EXT_NAME, ipc.SIMCMD_EXT_LAYOUT, true)
  if okExt and resExt ~= nil then
    mmExt = resExt
  else
    mmExt = nil
    pcall(AC.warn, '[ac_autonomy_bridge] sim-command extension unavailable: ' .. shortErr(resExt))
  end

  -- The mapping outlives script reloads (persist=true, and the relay keeps it open): continue the
  -- ack sequence and remember which request ids were already taken.
  if mm.ack_magic == ipc.MAGIC_SIMCMD_ACK and mm.ack_abi_version == ipc.SIMCMD_ABI_VERSION then
    receivedId = tonumber(mm.received_command_id) or 0
    last.id = tonumber(mm.acked_command_id) or 0
    last.command = tonumber(mm.acked_command) or 0
    last.result = tonumber(mm.result) or 0
    last.api = tonumber(mm.api_used_mask) or 0
    last.message = ''
  end
  ackSeq = math.max(tonumber(mm.ack_seq_begin) or 0, tonumber(mm.ack_seq_end) or 0)
  if ackSeq % 2 == 1 then ackSeq = ackSeq + 1 end

  local A = libAc()
  if hasFn(A, 'onCarJumped') then
    jumpHookOk = pcall(A.onCarJumped, 0, function() jumpCount = jumpCount + 1 end)
  end
  if hasFn(A, 'onSessionStart') then
    sessionHookOk = pcall(A.onSessionStart, function() sessionStartCount = sessionStartCount + 1 end)
  end

  -- A command taken by a previous instance of this script but never acknowledged was interrupted by a
  -- script reload. For RESTART_SESSION that reload is the expected effect, so report it as executed.
  local req = readRequest()
  if req and req.id ~= 0 and req.id == receivedId and last.id ~= receivedId and req.command ~= ipc.SIMCMD_NONE then
    if req.command == ipc.SIMCMD_RESTART_SESSION then
      finish(req, ipc.SIMRES_NOT_VERIFIED, ipc.SIMAPI_TRY_TO_RESTART_SESSION,
        'script reloaded during restart_session (treated as restarted)')
    else
      finish(req, ipc.SIMRES_ERROR, 0, 'interrupted by a script reload')
    end
  end

  probe()
  lastProbeTime = os.preciseClock()
  writeAck()
  return true
end

function M.update(dt)
  if not mm or not ctx or not ctx.car then return end
  local now = os.preciseClock()
  if now - lastProbeTime >= PROBE_PERIOD_S then
    lastProbeTime = now
    probe()
  end
  if active then
    local ok, err = pcall(stepActive, dt)
    if not ok and active then
      finish(active.req, ipc.SIMRES_ERROR, active.api, 'verify: ' .. shortErr(err), active.frames, active.elapsedMs)
    end
  else
    local req = readRequest()
    if req and req.id ~= 0 and req.id ~= receivedId and req.command ~= ipc.SIMCMD_NONE then
      local ok, err = pcall(startCommand, req)
      if not ok then
        finish(req, ipc.SIMRES_ERROR, 0, 'start: ' .. shortErr(err))
      end
    end
  end
  if dirty then writeAck() end
end

-- A command that keeps the car from being driven (teleport/reset/restart); SET_VELOCITY does not.
function M.isBusy()
  return active ~= nil and active.kind ~= 'velocity'
end

function M.available()
  return mm ~= nil
end

-- Short status lines for the app window.
function M.describe()
  if not mm then return 'SimCmd: unavailable', '' end
  local names = {}
  local function add(bitv, name) if bit.band(capabilityMask, bitv) ~= 0 then names[#names + 1] = name end end
  add(ipc.SIMAPI_SET_CAR_POSITION, 'setPos')
  add(ipc.SIMAPI_RESET_CAR, 'resetCar')
  add(ipc.SIMAPI_TRY_TO_RESTART_SESSION, 'restart')
  add(ipc.SIMAPI_TRY_TO_TELEPORT_TO_PITS, 'pits')
  add(ipc.SIMAPI_REQUEST_EXTENSION, 'velocity')
  local line1 = string.format('SimCmd: %s | physics.allowed=%d resetAllowed=%d',
    table.concat(names, ','), physicsAllowed, resetAllowed)
  local status = active and ('executing #' .. tostring(active.req.id)) or
    string.format('last #%d cmd=%d result=%d %s', last.id, last.command, last.result, last.message)
  return line1, status
end

return M
