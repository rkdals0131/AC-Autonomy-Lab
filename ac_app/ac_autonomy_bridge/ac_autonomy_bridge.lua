-- AC-Autonomy-Lab hookless CSP Lua bridge app.
-- Exposes vehicle GT/dynamics/wheels, demand-driven GPU RGB+Depth sensors,
-- safe drive-by-wire via ac.overrideCarControls(0), and 3D world overlays.

local ffi = require('ffi')
local bit = require('bit')
local ipc = require('ipc_defs')
-- Optional sim-command executor (teleport/reset for unattended experiments). A missing or broken
-- module must never take the bridge down, so it is loaded and driven through pcall.
local simCmdLoaded, simCmd = pcall(require, 'sim_commands')
if not simCmdLoaded then
  pcall(ac.warn, '[ac_autonomy_bridge] sim_commands.lua not loaded: ' .. tostring(simCmd))
  simCmd = nil
end
local simCmdError = nil

-- Win32 QPC + PID for exact steady-clock alignment with Windows C++ ac_relay.
local win32Ok = pcall(ffi.cdef, [[
  int QueryPerformanceCounter(int64_t* lpPerformanceCount);
  int QueryPerformanceFrequency(int64_t* lpFrequency);
  uint32_t GetCurrentProcessId(void);
]])

local qpcCounter = ffi.new('int64_t[1]')
local qpcFreq = ffi.new('int64_t[1]')
local qpcScaleToNs = 0.0
local producerPid = 0

if win32Ok then
  local okFreq = pcall(function()
    if ffi.C.QueryPerformanceFrequency(qpcFreq) ~= 0 and tonumber(qpcFreq[0]) > 0 then
      qpcScaleToNs = 1e9 / tonumber(qpcFreq[0])
    end
    producerPid = tonumber(ffi.C.GetCurrentProcessId()) or 0
  end)
  if not okFreq then
    qpcScaleToNs = 0.0
  end
end

local function nowQpcNs()
  if qpcScaleToNs > 0.0 then
    ffi.C.QueryPerformanceCounter(qpcCounter)
    return math.floor(tonumber(qpcCounter[0]) * qpcScaleToNs)
  end
  return math.floor(os.preciseClock() * 1e9)
end
-- Host stamps in our clock may be up to this far in the future (relay offset estimate jitter) before
-- they count as made for another clock origin (same value as ac_core::kStampFutureToleranceMs).
local STAMP_FUTURE_TOLERANCE_MS = 50.0

-- Open / create shared memory files (CSP automatically maps them in Local\ session namespace).
local stateMm = ac.writeMemoryMappedFile(ipc.SHM_STATE_NAME, ipc.STATE_LAYOUT, true)
local controlMm = ac.writeMemoryMappedFile(ipc.SHM_CONTROL_NAME, ipc.CONTROL_LAYOUT, true)
local overlayMm = ac.writeMemoryMappedFile(ipc.SHM_OVERLAY_NAME, ipc.OVERLAY_LAYOUT, true)

local sim = ac.getSim()
local car = ac.getCar(0)

local sessionId = math.floor(os.time()) * 1000 + math.random(0, 999)
local frameIndex = 0
local stateSeq = 0
local pausedSimTimeUs = 0
local lastSimTimeMs = sim.time or 0

-- Drive-by-wire safety state
local armed = false
local activeEpoch = 0
local activeOwnerHash = 0
local lastCmdSeq = 0
local lastCmdRecvTime = 0.0
local disarmReason = ipc.DISARM_NONE
local userSteerHoldTime = 0.0
local lastGearUpPulses = 0
local lastGearDownPulses = 0
local appliedGas = 0.0
local appliedBrake = 0.0
local appliedSteerNorm = 0.0
local showSensorMounts3D = true
local uiManualPanic = false
-- Takeover/panic disarms latch against the epoch they happened in: the host keeps streaming that
-- epoch, so only a new arm request (a different epoch) may engage again. nil = no latch.
local latchedEpoch = nil
local latchedReason = ipc.DISARM_NONE
-- Our brake command of the frame before last; physics may still be reporting it.
local prevAppliedBrake = 0.0

-- Raw user steering for takeover detection. While our override is active, both
-- physics.getCarInputControls().steer and ac.getControllerSteerValue() report the overridden value
-- (verified in-game), so the device is read directly, as AC's controls.ini configures it.
-- Gamepads (INPUT_METHOD=X360) are supported; for wheels and keyboard this stays nil and steering
-- takeover is off (brake takeover and F11 still work).
local userSteerSource = nil
local function initUserSteerSource()
  local ok, cfg = pcall(ac.INIConfig.load, ac.getFolder(ac.FolderID.Cfg) .. '/controls.ini', ac.INIFormat.Default)
  if not ok or not cfg then return end
  if cfg:get('HEADER', 'INPUT_METHOD', '') ~= 'X360' then return end
  local pad = cfg:get('X360', 'JOYPAD_INDEX', 0)
  local axis = ac.GamepadAxis.LeftThumbX
  if cfg:get('X360', 'STEER_THUMB', 'LEFT') == 'RIGHT' then axis = ac.GamepadAxis.RightThumbX end
  userSteerSource = function() return ac.getGamepadAxisValue(pad, axis) end
end
pcall(initUserSteerSource)

local function rawUserSteer()
  if not userSteerSource then return nil end
  local ok, v = pcall(userSteerSource)
  if ok and type(v) == 'number' then return v end
  return nil
end

-- Dynamic GPU camera slots (demand-driven from ac_relay)
local sceneRoot = nil
local lastAppliedCfgSeq = 0
local relayAlive = false
local lastRelayHeartbeatSeen = 0
local lastRelayHeartbeatLocalTime = 0.0

-- EXT(CSP): a shared canvas has no cross-process GPU sync, so the relay's copy may hold another render than the
-- state announces. Tag pixels (layout: bridge/common/depth_frame_tag.hpp) carry this render's frame id and time.
local DEPTH_LINEARIZE_SHADER = [[
float4 main(PS_IN pin) {
  int2 px = int2(pin.PosH.xy);
  int k = -1;
  if (px.y == 0 && px.x < 4) k = px.x;
  else if (px.y == int(gH) - 1 && px.x >= int(gW) - 4) k = px.x - (int(gW) - 4);
  if (k >= 0) return float4(k == 0 ? gTag0 : (k == 1 ? gTag1 : (k == 2 ? gTag2 : gTag3)), 0.0, 0.0, 1.0);
  float d = txDepth.SampleLevel(samPointClamp, pin.Tex, 0).r;
  float denom = d * gM34 - gM33;
  float z = (abs(denom) > 1e-6) ? abs((gM43 - d * gM44) / denom) : 0.0;
  if (z < gNear * 0.9 || z > gFar * 0.999) {
    z = 0.0;
  }
  return float4(z, 0.0, 0.0, 1.0);
}
]]

local camSlots = {}
for i = 1, ipc.MAX_CAMERAS do
  camSlots[i] = {
    enabled = false,
    wantRgb = false,
    wantDepth = false,
    width = 0,
    height = 0,
    fov = 70.0,
    nearM = 0.2,
    farM = 80.0,
    targetHz = 10.0,
    mountPos = vec3(0, 0, 1),
    mountRpyDeg = vec3(0, 0, 0),
    shot = nil,
    depthCanvas = nil,
    rgbHandle = 0,
    depthHandle = 0,
    frameId = 0,
    captureSimUs = 0,
    lastRenderTime = 0.0,
    worldPos = vec3(),
    worldLook = vec3(0, 0, 1),
    worldUp = vec3(0, 1, 0),
    projFlat = {},
  }
end

local function writeCString(dst, maxLen, str)
  if not str then str = '' end
  local len = math.min(#str, maxLen - 1)
  ffi.fill(dst, maxLen, 0)
  if len > 0 then
    ffi.copy(dst, str, len)
  end
end

local function copyVec3ToDouble(dst, v)
  dst[0] = v.x
  dst[1] = v.y
  dst[2] = v.z
end

local function computeCarBasis(c)
  local fwd = c.look:clone():normalize()
  local up = c.up:clone():normalize()
  -- Right-handed FLU in AC world space: left = up x fwd (verified against AC right-handed East/Up/South).
  local left = math.cross(up, fwd):normalize()
  up = math.cross(fwd, left):normalize()
  -- Nominal ground point under rear axle center using rear wheels (2=RL, 3=RR)
  local basePos = c.position:clone()
  if c.wheels and c.wheels[2] and c.wheels[3] then
    local rl = c.wheels[2]
    local rr = c.wheels[3]
    local rearMid = (rl.position + rr.position) * 0.5
    local radius = 0.5 * ((rl.tyreLoadedRadius > 0.05 and rl.tyreLoadedRadius or rl.tyreRadius) +
                          (rr.tyreLoadedRadius > 0.05 and rr.tyreLoadedRadius or rr.tyreRadius))
    if radius < 0.05 then radius = 0.22 end
    basePos = rearMid - up * radius
  end
  return basePos, fwd, left, up
end

local function mountToWorld(basePos, fwd, left, up, mountPos, mountRpyDeg)
  local worldPos = basePos + fwd * mountPos.x + left * mountPos.y + up * mountPos.z
  local roll = math.rad(mountRpyDeg.x)
  local pitch = math.rad(mountRpyDeg.y)
  local yaw = math.rad(mountRpyDeg.z)
  local cr, sr = math.cos(roll), math.sin(roll)
  local cp, sp = math.cos(pitch), math.sin(pitch)
  local cy, sy = math.cos(yaw), math.sin(yaw)

  -- R = Rz(yaw) * Ry(pitch) * Rx(roll) in ROS FLU (+x fwd, +y left, +z up)
  local cfX = cy * cp
  local cfY = sy * cp
  local cfZ = -sp

  local cuX = cy * sp * cr + sy * sr
  local cuY = sy * sp * cr - cy * sr
  local cuZ = cp * cr

  local worldLook = (fwd * cfX + left * cfY + up * cfZ):normalize()
  local worldUp = (fwd * cuX + left * cuY + up * cuZ):normalize()
  return worldPos, worldLook, worldUp
end

local function releaseControls(reason)
  local ctrl = ac.overrideCarControls(0)
  if ctrl then
    ctrl.steer = math.huge
    ctrl.gas = 0
    ctrl.brake = 0
    ctrl.brakeBalanceUp = false
    ctrl.brakeBalanceDown = false
    ctrl.clutch = 1
    ctrl.handbrake = 0
    ctrl.requestedGearIndex = 0
    ctrl.gearUp = false
    ctrl.gearDown = false
  end
  armed = false
  appliedGas = 0.0
  if appliedBrake > prevAppliedBrake then prevAppliedBrake = appliedBrake end
  appliedBrake = 0.0
  appliedSteerNorm = 0.0
  if reason ~= nil then
    disarmReason = reason
  end
end

local function disposeCameraSlot(slot)
  if slot.shot then
    slot.shot:dispose()
    slot.shot = nil
  end
  if slot.depthCanvas then
    slot.depthCanvas:dispose()
    slot.depthCanvas = nil
  end
  slot.rgbHandle = 0
  slot.depthHandle = 0
end

local function reconcileCameras()
  if controlMm.magic ~= ipc.MAGIC_CONTROL or controlMm.abi_version ~= ipc.ABI_VERSION then
    return
  end

  local s1 = tonumber(controlMm.cfg_seq_begin)
  ac.memoryBarrier()
  if s1 == 0 or (s1 % 2) == 1 then return end

  local hb = tonumber(controlMm.relay_heartbeat_qpc_ns)
  local showMounts = controlMm.show_sensor_mounts_3d ~= 0
  local camCount = math.min(tonumber(controlMm.camera_count) or 0, ipc.MAX_CAMERAS)

  local parsed = {}
  for i = 1, ipc.MAX_CAMERAS do
    local src = controlMm.cameras[i - 1]
    parsed[i] = {
      enabled = (i <= camCount) and (src.enabled ~= 0),
      wantRgb = src.want_rgb ~= 0,
      wantDepth = src.want_depth ~= 0,
      width = tonumber(src.width) or 0,
      height = tonumber(src.height) or 0,
      fov = tonumber(src.fov_deg) or 70.0,
      nearM = tonumber(src.near_m) or 0.2,
      farM = tonumber(src.far_m) or 80.0,
      targetHz = math.max(1.0, tonumber(src.target_hz) or 10.0),
      mountPos = vec3(src.mount_pos_base_m[0], src.mount_pos_base_m[1], src.mount_pos_base_m[2]),
      mountRpyDeg = vec3(src.mount_rpy_deg[0], src.mount_rpy_deg[1], src.mount_rpy_deg[2]),
    }
  end
  ac.memoryBarrier()
  local s2 = tonumber(controlMm.cfg_seq_end)
  local s3 = tonumber(controlMm.cfg_seq_begin)
  if s1 ~= s2 or s1 ~= s3 then return end

  local nowLocal = os.preciseClock()
  if hb ~= lastRelayHeartbeatSeen and hb ~= 0 then
    lastRelayHeartbeatSeen = hb
    lastRelayHeartbeatLocalTime = nowLocal
  end
  relayAlive = (nowLocal - lastRelayHeartbeatLocalTime) < 1.5
  showSensorMounts3D = showMounts

  if s1 == lastAppliedCfgSeq then return end
  lastAppliedCfgSeq = s1

  for i = 1, ipc.MAX_CAMERAS do
    local p = parsed[i]
    local slot = camSlots[i]
    local needRecreate = (not p.enabled) or (not p.wantRgb and not p.wantDepth)
      or (slot.width ~= p.width) or (slot.height ~= p.height)
      or (p.wantDepth and slot.depthCanvas == nil)

    slot.enabled = p.enabled
    slot.wantRgb = p.wantRgb
    slot.wantDepth = p.wantDepth
    slot.fov = p.fov
    slot.nearM = p.nearM
    slot.farM = p.farM
    slot.targetHz = p.targetHz
    slot.mountPos = p.mountPos
    slot.mountRpyDeg = p.mountRpyDeg

    if needRecreate then
      disposeCameraSlot(slot)
      slot.width = p.width
      slot.height = p.height
    end

    if slot.enabled and (slot.wantRgb or slot.wantDepth) and slot.width >= 64 and slot.height >= 64 then
      if not sceneRoot then
        sceneRoot = ac.findNodes('sceneRoot:yes')
      end
      if not slot.shot then
        slot.shot = ac.GeometryShot(
          sceneRoot,
          vec2(slot.width, slot.height),
          1,
          true,
          render.AntialiasingMode.None,
          render.TextureFormat.R8G8B8A8.UNorm,
          render.TextureFlags.Shared
        )
        slot.shot:setOriginalLighting(true)
        slot.shot:setSky(true)
        slot.shot:setTransparentPass(true)
        slot.shot:setOpaqueAlphaFix(true)
        slot.shot:setClippingPlanes(slot.nearM, slot.farM)
        slot.rgbHandle = tonumber(slot.shot:sharedHandle(true)) or 0
      else
        slot.shot:setClippingPlanes(slot.nearM, slot.farM)
      end
      if slot.wantDepth and not slot.depthCanvas then
        slot.depthCanvas = ui.ExtraCanvas(
          vec2(slot.width, slot.height),
          1,
          render.AntialiasingMode.None,
          render.TextureFormat.R32.Float,
          render.TextureFlags.Shared
        )
        slot.depthHandle = tonumber(slot.depthCanvas:sharedHandle(true)) or 0
      end
    end
  end
end

render.onSceneReady(function()
  reconcileCameras()
  if not relayAlive or not car then return end
  local nowLocal = os.preciseClock()
  local basePos, fwd, left, up = computeCarBasis(car)

  for i = 1, ipc.MAX_CAMERAS do
    local slot = camSlots[i]
    if slot.enabled and slot.shot and (slot.wantRgb or slot.wantDepth) then
      local period = 1.0 / math.max(1.0, slot.targetHz)
      if (nowLocal - slot.lastRenderTime) >= period * 0.92 then
        slot.lastRenderTime = nowLocal
        local wPos, wLook, wUp = mountToWorld(basePos, fwd, left, up, slot.mountPos, slot.mountRpyDeg)
        slot.worldPos = wPos
        slot.worldLook = wLook
        slot.worldUp = wUp
        slot.shot:update(wPos, wLook, wUp, slot.fov)

        local pm = slot.shot:projectionMatrix()
        slot.projFlat = {
          pm.row1.x, pm.row1.y, pm.row1.z, pm.row1.w,
          pm.row2.x, pm.row2.y, pm.row2.z, pm.row2.w,
          pm.row3.x, pm.row3.y, pm.row3.z, pm.row3.w,
          pm.row4.x, pm.row4.y, pm.row4.z, pm.row4.w,
        }

        -- Render time on the paused-sim timeline: the car pose this frame was rendered with. publishState()
        -- runs before the render, so the frame reaches the relay with the next state (capture_age_us).
        local simNowMs = sim.time or lastSimTimeMs
        local ahead = (not sim.isPaused and simNowMs > lastSimTimeMs) and math.floor((simNowMs - lastSimTimeMs) * 1000.0) or 0
        local captureUs = pausedSimTimeUs + ahead
        local nextId = slot.frameId + 1

        if slot.wantDepth and slot.depthCanvas then
          slot.depthCanvas:updateWithShader({
            async = true,
            textures = { txDepth = slot.shot:depth() },
            values = {
              gM33 = pm.row3.z,
              gM34 = pm.row3.w,
              gM43 = pm.row4.z,
              gM44 = pm.row4.w,
              gNear = slot.nearM,
              gFar = slot.farM,
              gW = slot.width,
              gH = slot.height,
              gTag0 = -1234567.0,
              gTag1 = -(nextId % 16777216) - 1,
              gTag2 = -(math.floor(captureUs / 1048576) % 16777216) - 1,
              gTag3 = -(captureUs % 1048576) - 1,
            },
            shader = DEPTH_LINEARIZE_SHADER,
          })
          slot.depthHandle = tonumber(slot.depthCanvas:sharedHandle(true)) or slot.depthHandle
        end
        slot.rgbHandle = tonumber(slot.shot:sharedHandle(true)) or slot.rgbHandle
        slot.captureSimUs = captureUs
        slot.frameId = nextId
      end
    end
  end
end)

local function latchDisarm(reason, epoch)
  releaseControls(reason)
  latchedEpoch = epoch
  latchedReason = reason
end

-- Epoch the host is streaming right now (or the last processed one), so a panic also blocks an arm
-- that has not been processed yet (e.g. requested while paused). One aligned 64-bit field: a plain read is enough.
local function currentHostEpoch()
  if controlMm.magic == ipc.MAGIC_CONTROL and controlMm.abi_version == ipc.ABI_VERSION then
    local e = tonumber(controlMm.epoch) or 0
    if e ~= 0 then return e end
  end
  return activeEpoch
end

local function processDriveCommands(dt)
  local nowLocal = os.preciseClock()
  if uiManualPanic or ac.isKeyDown(ac.KeyIndex.F11) then
    uiManualPanic = false
    latchDisarm(ipc.DISARM_PANIC_F11, currentHostEpoch())
    return
  end
  -- No driving while a sim command (teleport/reset/restart) is executing or being verified.
  if simCmd and simCmd.isBusy() then
    if armed then releaseControls(ipc.DISARM_SIM_COMMAND) end
    return
  end
  if sim.isPaused then
    if armed then releaseControls(ipc.DISARM_PAUSED) end
    return
  end
  if sim.isReplayActive then
    if armed then releaseControls(ipc.DISARM_REPLAY) end
    return
  end

  if controlMm.magic ~= ipc.MAGIC_CONTROL or controlMm.abi_version ~= ipc.ABI_VERSION then
    if armed then releaseControls(ipc.DISARM_TIMEOUT) end
    return
  end

  local s1 = tonumber(controlMm.cmd_seq_begin)
  ac.memoryBarrier()
  if s1 == 0 or (s1 % 2) == 1 then return end

  local armReq = controlMm.arm_requested ~= 0
  local axesMask = tonumber(controlMm.axes_mask) or 0
  local epoch = tonumber(controlMm.epoch) or 0
  local seq = tonumber(controlMm.sequence) or 0
  local sentQpc = tonumber(controlMm.sent_qpc_ns) or 0
  local leaseMs = tonumber(controlMm.lease_timeout_ms) or 200
  local cmdFlags = tonumber(controlMm.cmd_flags) or 0
  local ownerHash = tonumber(controlMm.owner_hash) or 0
  local steerNorm = tonumber(controlMm.steer_norm) or 0.0
  local throttle = tonumber(controlMm.throttle) or 0.0
  local brake = tonumber(controlMm.brake) or 0.0
  local clutch = tonumber(controlMm.clutch) or 1.0
  local reqGear = tonumber(controlMm.requested_gear) or -2
  local gearUpP = tonumber(controlMm.gear_up_pulses) or 0
  local gearDownP = tonumber(controlMm.gear_down_pulses) or 0

  ac.memoryBarrier()
  local s2 = tonumber(controlMm.cmd_seq_end)
  local s3 = tonumber(controlMm.cmd_seq_begin)
  if s1 ~= s2 or s1 ~= s3 then return end

  if not armReq then
    if armed then releaseControls(ipc.DISARM_HOST) end
    return
  end

  if epoch ~= activeEpoch then
    activeEpoch = epoch
    activeOwnerHash = ownerHash
    lastCmdSeq = seq
    lastCmdRecvTime = nowLocal
    lastGearUpPulses = gearUpP
    lastGearDownPulses = gearDownP
    disarmReason = ipc.DISARM_NONE
  elseif seq > lastCmdSeq then
    lastCmdSeq = seq
    lastCmdRecvTime = nowLocal
  end

  if latchedEpoch ~= nil then
    if epoch == latchedEpoch then
      -- Still latched: stay in passthrough and keep reporting why.
      releaseControls(latchedReason)
      userSteerHoldTime = 0.0
      return
    end
    latchedEpoch = nil -- a new arm request (different epoch) clears the latch
  end

  -- Watchdog check: local arrival delta, and the age of the host's write stamp. The relay stamps
  -- sent_qpc_ns in OUR clock (nowQpcNs, mapped from its QPC via our state qpc_ns) and sets
  -- CMD_FLAG_STAMP_PRODUCER_CLOCK; CSP blocks ffi.C, so we have no QPC and an unflagged (host QPC)
  -- stamp can only be aged when QPC works here. A stamp clearly in the future was made for another
  -- clock origin (e.g. before a script reload): treat it as stale.
  local ageMs = (nowLocal - lastCmdRecvTime) * 1000.0
  local stampOwnClock = bit.band(cmdFlags, ipc.CMD_FLAG_STAMP_PRODUCER_CLOCK) ~= 0
  if sentQpc > 0 and (stampOwnClock or qpcScaleToNs > 0.0) then
    local stampAgeMs = (nowQpcNs() - sentQpc) * 1e-6
    if stampAgeMs < -STAMP_FUTURE_TOLERANCE_MS then stampAgeMs = math.huge end
    if stampAgeMs > ageMs then ageMs = stampAgeMs end
  end
  if ageMs > math.max(50, leaseMs) then
    releaseControls(ipc.DISARM_TIMEOUT)
    return
  end

  -- Human takeover check.
  -- Brake: the input physics sees is max(user, our command), so only braking beyond what we
  -- commanded in the last two frames counts as the user.
  local rawInput = physics.getCarInputControls()
  if rawInput and rawInput.brake > math.max(appliedBrake, prevAppliedBrake) + 0.08 then
    latchDisarm(ipc.DISARM_USER_BRAKE, epoch)
    return
  end
  -- Steering: our steer replaces the user's, so read the device itself (see rawUserSteer).
  local userSteer = rawUserSteer()
  if userSteer and math.abs(userSteer) > 0.25 then
    userSteerHoldTime = userSteerHoldTime + dt
    if userSteerHoldTime > 0.30 then
      latchDisarm(ipc.DISARM_USER_STEER, epoch)
      return
    end
  else
    userSteerHoldTime = 0.0
  end
  local lastAppliedBrake = appliedBrake

  local ctrl = ac.overrideCarControls(0)
  if not ctrl then
    armed = false
    return
  end

  armed = true
  disarmReason = ipc.DISARM_NONE
  if bit.band(axesMask, ipc.AXIS_STEER) ~= 0 then
    -- ROS steering convention (+left) -> AC steer convention (+right)
    local acSteer = math.clamp(-steerNorm, -1.0, 1.0)
    ctrl.steer = acSteer
    appliedSteerNorm = steerNorm
  else
    ctrl.steer = math.huge
    appliedSteerNorm = 0.0
  end

  if bit.band(axesMask, ipc.AXIS_PEDALS) ~= 0 then
    ctrl.gas = math.clamp(throttle, 0.0, 1.0)
    ctrl.brake = math.clamp(brake, 0.0, 1.0)
    ctrl.clutch = math.clamp(clutch, 0.0, 1.0)
    appliedGas = ctrl.gas
    appliedBrake = ctrl.brake
  else
    ctrl.gas = 0
    ctrl.brake = 0
    ctrl.clutch = 1
    appliedGas = 0.0
    appliedBrake = 0.0
  end
  prevAppliedBrake = lastAppliedBrake

  if bit.band(axesMask, ipc.AXIS_GEAR) ~= 0 then
    if reqGear >= 1 then
      -- CSP's requestedGearIndex counts AC's internal gears (0 = R, 1 = N, 2 = 1st): measured in game
      -- (CSP 0.2.11), sending 1 left the car in neutral and 2 engaged 1st.
      ctrl.requestedGearIndex = reqGear + 1
    elseif reqGear == 0 then
      ctrl.requestedGearIndex = 1
    elseif reqGear == -1 then
      ctrl.requestedGearIndex = -1 -- documented as "engage reverse"; not yet checked in game
    else
      ctrl.requestedGearIndex = 0
    end
    if gearUpP > lastGearUpPulses then
      ctrl.gearUp = true
      lastGearUpPulses = gearUpP
    end
    if gearDownP > lastGearDownPulses then
      ctrl.gearDown = true
      lastGearDownPulses = gearDownP
    end
  else
    ctrl.requestedGearIndex = 0
  end
end

local function publishState()
  if not car then return end
  frameIndex = frameIndex + 1

  local simTimeMs = sim.time or 0
  if not sim.isPaused and simTimeMs > lastSimTimeMs then
    pausedSimTimeUs = pausedSimTimeUs + math.floor((simTimeMs - lastSimTimeMs) * 1000.0)
  end
  lastSimTimeMs = simTimeMs

  local rawInput = physics.getCarInputControls()
  local ctrl = ac.overrideCarControls(0)

  local flags = 0
  if sim.isPaused then flags = bit.bor(flags, ipc.FLAG_PAUSED) end
  if sim.isReplayActive then flags = bit.bor(flags, ipc.FLAG_REPLAY) end
  if car.physicsAvailable then flags = bit.bor(flags, ipc.FLAG_PHYSICS_AVAILABLE) end
  if armed then flags = bit.bor(flags, ipc.FLAG_ARMED) end
  if ctrl and ctrl:active() then flags = bit.bor(flags, ipc.FLAG_OVERRIDE_ACTIVE) end

  stateSeq = stateSeq + 1
  stateMm.seq_begin = stateSeq
  ac.memoryBarrier()

  stateMm.magic = ipc.MAGIC_STATE
  stateMm.abi_version = ipc.ABI_VERSION
  stateMm.producer_pid = producerPid
  stateMm.flags = flags
  stateMm.session_id = sessionId
  stateMm.frame_index = frameIndex
  stateMm.qpc_ns = nowQpcNs()
  stateMm.sim_time_us = math.floor(simTimeMs * 1000.0)
  stateMm.paused_sim_time_us = pausedSimTimeUs
  stateMm.active_epoch = activeEpoch
  stateMm.last_cmd_seq = lastCmdSeq
  stateMm.disarm_reason = disarmReason
  stateMm.active_owner_hash = activeOwnerHash

  if frameIndex == 1 then
    writeCString(stateMm.car_id, 64, ac.getCarID(0) or car:id())
    writeCString(stateMm.track_id, 64, ac.getTrackID())
    writeCString(stateMm.track_layout, 64, ac.getTrackLayout() or '')
  end

  stateMm.mass_kg = car.mass
  stateMm.steer_lock_deg = car.steerLock
  stateMm.cg_height_m = car.cgHeight
  stateMm.rpm_limiter = car.rpmLimiter
  stateMm.gear_count = car.gearCount
  stateMm.traction_type = car.tractionType

  copyVec3ToDouble(stateMm.pos_ac, car.position)
  copyVec3ToDouble(stateMm.vel_ac, car.velocity)
  copyVec3ToDouble(stateMm.look_ac, car.look)
  copyVec3ToDouble(stateMm.up_ac, car.up)
  copyVec3ToDouble(stateMm.local_vel, car.localVelocity)
  copyVec3ToDouble(stateMm.accel_g, car.acceleration)
  copyVec3ToDouble(stateMm.angular_vel_ac, car.angularVelocity)
  copyVec3ToDouble(stateMm.local_angular_vel, car.localAngularVelocity)
  copyVec3ToDouble(stateMm.ground_normal_ac, car.groundNormal)
  stateMm.ground_dist_m = car.groundDistance
  stateMm.spline_pos = car.splinePosition
  stateMm.lap_count = car.lapCount
  stateMm.lap_time_ms = car.lapTimeMs

  stateMm.speed_mps = car.speedMs
  stateMm.rpm = car.rpm
  stateMm.gear = car.gear
  stateMm.engaged_gear = car.engagedGear
  stateMm.gas_applied = car.gas
  stateMm.brake_applied = car.brake
  stateMm.clutch_applied = car.clutch
  stateMm.handbrake_applied = car.handbrake
  stateMm.steer_deg_applied = car.steer
  stateMm.user_gas = rawInput and rawInput.gas or car.gas
  stateMm.user_brake = rawInput and rawInput.brake or car.brake
  stateMm.user_steer = rawUserSteer() or (rawInput and rawInput.steer) or 0.0
  stateMm.drivetrain_torque_nm = car.drivetrainTorque
  stateMm.drivetrain_power_w = car.drivetrainPower
  stateMm.kers_charge = car.kersCharge
  stateMm.fuel_l = car.fuel

  for i = 0, 3 do
    local w = car.wheels[i]
    local dst = stateMm.wheels[i]
    copyVec3ToDouble(dst.pos_ac, w.position)
    copyVec3ToDouble(dst.contact_pos_ac, w.contactPoint)
    copyVec3ToDouble(dst.look_ac, w.look)
    dst.angular_speed_radps = w.angularSpeed
    dst.tyre_radius_m = w.tyreRadius
    dst.tyre_loaded_radius_m = w.tyreLoadedRadius
    dst.suspension_travel_m = w.suspensionTravel
    dst.load_n = w.load
    dst.slip_angle_deg = w.slipAngle
    dst.slip_ratio = w.slipRatio
    dst.fx = w.fx
    dst.fy = w.fy
    dst.mz = w.mz
    dst.surface_grip = w.surfaceGrip
    dst.on_ground = (w.load > 1.0) and 1 or 0
  end

  for i = 1, ipc.MAX_CAMERAS do
    local slot = camSlots[i]
    local dst = stateMm.cameras[i - 1]
    dst.enabled = (slot.enabled and slot.shot ~= nil) and 1 or 0
    dst.frame_id = slot.frameId
    dst.rgb_shared_handle = slot.rgbHandle
    dst.depth_shared_handle = slot.depthHandle
    copyVec3ToDouble(dst.world_pos_ac, slot.worldPos)
    copyVec3ToDouble(dst.world_look_ac, slot.worldLook)
    copyVec3ToDouble(dst.world_up_ac, slot.worldUp)
    for k = 1, 16 do
      dst.proj_matrix[k - 1] = slot.projFlat[k] or 0.0
    end
    dst.width = slot.width
    dst.height = slot.height
    dst.fov_deg = slot.fov
    dst.near_m = slot.nearM
    dst.far_m = slot.farM
    dst.has_depth = (slot.wantDepth and slot.depthHandle ~= 0) and 1 or 0
    local age = pausedSimTimeUs - slot.captureSimUs
    dst.capture_age_us = (slot.frameId > 0 and age > 0) and math.min(age, 4000000000) or 0
  end

  ac.memoryBarrier()
  stateSeq = stateSeq + 1
  stateMm.seq_end = stateSeq
  ac.memoryBarrier()
  stateMm.seq_begin = stateSeq
end

-- Called by sim_commands.lua when a command starts executing: release the drive override and latch
-- the epoch that was streaming, so driving resumes only after a fresh arm (new epoch). An existing
-- takeover/panic latch on that epoch keeps its own reason (it must still read as a human takeover).
local function onSimCommandStart()
  local hostEpoch = currentHostEpoch()
  if latchedEpoch ~= nil and latchedEpoch == hostEpoch then
    releaseControls(latchedReason)
  else
    latchDisarm(ipc.DISARM_SIM_COMMAND, hostEpoch)
  end
  userSteerHoldTime = 0.0
end

if simCmd then
  local okInit, initRes = pcall(simCmd.init, {
    ac = ac,
    physics = physics,
    vec3 = vec3,
    car = car,
    sim = sim,
    producerPid = producerPid,
    sessionId = sessionId,
    nowQpcNs = nowQpcNs,
    qpcAvailable = function() return qpcScaleToNs > 0.0 end,
    onCommandStart = onSimCommandStart,
  })
  if not okInit then
    simCmdError = tostring(initRes)
    pcall(ac.warn, '[ac_autonomy_bridge] sim_commands.init failed: ' .. simCmdError)
    simCmd = nil
  elseif initRes ~= true then
    simCmdError = 'sim-command channel unavailable'
  end
end

function script.update(dt)
  if not car then return end
  if simCmd then
    local okSim, errSim = pcall(simCmd.update, dt)
    if not okSim and simCmdError == nil then
      simCmdError = tostring(errSim)
      pcall(ac.warn, '[ac_autonomy_bridge] sim_commands.update failed: ' .. simCmdError)
    end
  end
  processDriveCommands(dt)
  publishState()
end

function draw3D()
  if not car then return end

  -- 1. Optional 3D visualization of configured sensor mounts on the car (verify with F5 orbit cam)
  if showSensorMounts3D then
    local basePos, fwd, left, up = computeCarBasis(car)
    render.debugArrow(basePos, basePos + fwd * 0.45, 0.05, rgbm(1, 0, 0, 1))
    render.debugArrow(basePos, basePos + left * 0.45, 0.05, rgbm(0, 1, 0, 1))
    render.debugArrow(basePos, basePos + up * 0.45, 0.05, rgbm(0, 0.5, 1, 1))
    for i = 1, ipc.MAX_CAMERAS do
      local slot = camSlots[i]
      if slot.enabled then
        local wPos, wLook, wUp = mountToWorld(basePos, fwd, left, up, slot.mountPos, slot.mountRpyDeg)
        local wRight = math.cross(wLook, wUp):normalize()
        render.debugSphere(wPos, 0.04, rgbm(0, 1, 1, 1))
        render.debugArrow(wPos, wPos + wLook * 0.6, 0.04, rgbm(0, 1, 1, 1))
        local halfH = math.tan(math.rad(slot.fov * 0.5)) * 0.5
        local aspect = (slot.height > 0) and (slot.width / slot.height) or 1.77
        local halfW = halfH * aspect
        local fc = wPos + wLook * 0.5
        local c1 = fc + wUp * halfH - wRight * halfW
        local c2 = fc + wUp * halfH + wRight * halfW
        local c3 = fc - wUp * halfH + wRight * halfW
        local c4 = fc - wUp * halfH - wRight * halfW
        local fcol = rgbm(0, 0.9, 1, 0.8)
        render.debugLine(wPos, c1, fcol)
        render.debugLine(wPos, c2, fcol)
        render.debugLine(wPos, c3, fcol)
        render.debugLine(wPos, c4, fcol)
        render.debugLine(c1, c2, fcol)
        render.debugLine(c2, c3, fcol)
        render.debugLine(c3, c4, fcol)
        render.debugLine(c4, c1, fcol)
      end
    end
  end

  -- 2. Draw planned trajectory and markers pushed by ac_relay via AC_Autonomy_Overlay
  if overlayMm.magic ~= ipc.MAGIC_OVERLAY or overlayMm.abi_version ~= ipc.ABI_VERSION then
    return
  end
  local s1 = tonumber(overlayMm.seq_begin)
  ac.memoryBarrier()
  if s1 == 0 or (s1 % 2) == 1 then return end

  local pCount = math.min(tonumber(overlayMm.path_count) or 0, ipc.MAX_OVERLAY_PATH)
  local mCount = math.min(tonumber(overlayMm.marker_count) or 0, ipc.MAX_OVERLAY_MARKERS)

  if pCount >= 2 then
    local prev = vec3(overlayMm.path_points_ac[0][0], overlayMm.path_points_ac[0][1] + 0.06, overlayMm.path_points_ac[0][2])
    for i = 1, pCount - 1 do
      local pt = vec3(overlayMm.path_points_ac[i][0], overlayMm.path_points_ac[i][1] + 0.06, overlayMm.path_points_ac[i][2])
      local sr = math.clamp(overlayMm.path_points_ac[i][3], 0.0, 1.0)
      local col = rgbm(1.0 - sr, 0.3 + 0.7 * sr, 0.2, 0.9)
      render.debugLine(prev, pt, col)
      prev = pt
    end
  end

  for i = 0, mCount - 1 do
    local pos = vec3(overlayMm.markers_ac[i][0], overlayMm.markers_ac[i][1], overlayMm.markers_ac[i][2])
    local rad = math.max(0.05, overlayMm.markers_ac[i][3])
    local col = rgbm(overlayMm.markers_ac[i][4], overlayMm.markers_ac[i][5], overlayMm.markers_ac[i][6], overlayMm.markers_ac[i][7])
    render.debugSphere(pos, rad, col)
  end
end

function windowMain(dt)
  ui.text(string.format('AC Autonomy Lab Bridge | PID %d', producerPid))
  ui.separator()
  ui.text(string.format('Car: %s | Track: %s', ac.getCarID(0), ac.getTrackID()))
  ui.text(string.format('Relay: %s | Frame: %d', relayAlive and 'CONNECTED' or 'WAITING', frameIndex))
  ui.text(string.format('Drive: %s (disarm=%d)', armed and 'ARMED' or 'DISARMED', disarmReason))
  if armed then
    ui.text(string.format('  Cmd steer=%.2f gas=%.2f brake=%.2f', appliedSteerNorm, appliedGas, appliedBrake))
  end

  if ui.checkbox('Show 3D Sensor Mounts', showSensorMounts3D) then
    showSensorMounts3D = not showSensorMounts3D
  end
  if ui.button('PANIC DISARM (F11)', vec2(-1, 28)) then
    uiManualPanic = true
  end

  ui.separator()
  if simCmd then
    local okD, line1, line2 = pcall(simCmd.describe)
    if okD then
      ui.text(line1 or '')
      ui.text(line2 or '')
    end
  end
  if simCmdError then
    ui.text('SimCmd error: ' .. simCmdError)
  end

  ui.separator()
  ui.text('GPU Sensor Slots:')
  for i = 1, ipc.MAX_CAMERAS do
    local s = camSlots[i]
    if s.enabled and s.shot then
      ui.text(string.format('  [%d] %dx%d @%.0fHz rgb=%s depth=%s #%d',
        i - 1, s.width, s.height, s.targetHz,
        s.wantRgb and 'ON' or 'off', s.wantDepth and 'ON' or 'off', s.frameId))
    end
  end
end

ac.onRelease(function()
  releaseControls(ipc.DISARM_HOST)
  for i = 1, ipc.MAX_CAMERAS do
    disposeCameraSlot(camSlots[i])
  end
end)
