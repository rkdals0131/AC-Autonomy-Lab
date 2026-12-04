# Driver -> course node (/ac/perception/course_cmd, RELIABLE, depth 20). Contract: docs/16 section 2.
uint8 CMD_RESET = 1          # the car stands at the start from header.stamp on: drop the map, start episode `episode`

std_msgs/Header header       # stamp = time (pose clock) from which the car stands at the start
uint16 contract_version
uint8 cmd
string episode
