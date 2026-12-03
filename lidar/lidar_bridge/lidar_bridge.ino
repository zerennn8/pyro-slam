// USB <-> RPLIDAR A1 serial bridge for an Arduino Leonardo (ATmega32u4).
// On the Leonardo, D0/D1 are Serial1 and are NOT wired to the USB port,
// so this sketch copies bytes between them.
//
// Wiring (crossed):  lidar TX -> D0 (RX1)   lidar RX -> D1 (TX1)
//                    lidar 5V -> 5V         lidar GND -> GND
// On the PC, open the Leonardo's COM port (any baud) and talk to the lidar.

const unsigned long LIDAR_BAUD = 115200;

void setup() {
  Serial.begin(LIDAR_BAUD);   // USB CDC; the baud value is ignored
  Serial1.begin(LIDAR_BAUD);  // RPLIDAR on D0/D1
}

void loop() {
  uint8_t buf[64];
  int n;

  // PC -> lidar (commands)
  n = 0;
  while (Serial.available() && n < (int)sizeof(buf)) buf[n++] = Serial.read();
  if (n) Serial1.write(buf, n);

  // lidar -> PC (scan data); send in chunks so USB isn't flooded with 1-byte packets
  n = 0;
  while (Serial1.available() && n < (int)sizeof(buf)) buf[n++] = Serial1.read();
  if (n) Serial.write(buf, n);
}
