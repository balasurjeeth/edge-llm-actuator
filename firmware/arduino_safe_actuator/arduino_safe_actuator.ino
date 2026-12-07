#include <Servo.h>
#include <stdio.h>

namespace {
const uint8_t FRAME_START = 0xA5;
const uint8_t FRAME_END = 0x5A;
const uint8_t ACK = 0x06;
const uint8_t NACK = 0x15;
const uint8_t SERVO_SET = 0x01;
const uint8_t MOTOR_SET = 0x02;
const uint8_t PWM_SET = 0x03;
const uint8_t STOP = 0x04;
const uint8_t HEARTBEAT = 0x05;
const uint8_t TELEMETRY = 0x10;

const uint8_t SERVO_PIN = 9;
const uint8_t LIMIT_SWITCH_A_PIN = 2;
const uint8_t LIMIT_SWITCH_B_PIN = 3;
const int SERVO_MIN_DEG = 15;
const int SERVO_MAX_DEG = 165;
const int SERVO_REST_DEG = 90;
const uint32_t HEARTBEAT_TIMEOUT_MS = 2500;
const uint32_t SERVO_RAMP_MS = 600;
const uint32_t SERVO_UPDATE_MS = 20;
const uint8_t SERIAL_BYTES_PER_LOOP = 32;

const uint8_t NACK_UNKNOWN_COMMAND = 1;
const uint8_t NACK_BAD_LENGTH = 2;
const uint8_t NACK_OUT_OF_RANGE = 3;
const uint8_t NACK_HOST_OFFLINE = 4;
const uint8_t NACK_SEQUENCE_COLLISION = 5;

Servo servo;
bool servoAttached = false;
int currentAngle = SERVO_REST_DEG;
int moveStartAngle = SERVO_REST_DEG;
int targetAngle = SERVO_REST_DEG;
uint32_t moveStartedAt = 0;
uint32_t lastServoUpdateAt = 0;

bool heartbeatSeen = false;
bool watchdogTripped = true;
uint32_t lastHeartbeatAt = 0;

uint8_t rxFrame[7];
uint8_t rxLength = 0;
uint8_t rxExpectedLength = 0;
bool rxActive = false;

bool cachedRequest = false;
uint16_t cachedSequence = 0;
uint8_t cachedCommand = 0;
uint8_t cachedPayloadLength = 0;
uint8_t cachedPayload = 0;
uint8_t cachedResponse = ACK;
uint8_t cachedError = 0;

uint8_t crc8(const uint8_t *data, uint8_t length) {
  uint8_t checksum = 0;
  for (uint8_t i = 0; i < length; ++i) {
    checksum ^= data[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      checksum = (checksum & 0x80)
                     ? static_cast<uint8_t>((checksum << 1) ^ 0x07)
                     : static_cast<uint8_t>(checksum << 1);
    }
  }
  return checksum;
}

void sendFrame(uint8_t command, uint16_t sequence, const uint8_t *payload,
               uint8_t payloadLength) {
  uint8_t body[32];
  if (payloadLength > sizeof(body) - 4) {
    return;
  }
  body[0] = command;
  body[1] = static_cast<uint8_t>(sequence >> 8);
  body[2] = static_cast<uint8_t>(sequence);
  body[3] = payloadLength;
  if (payloadLength != 0) {
    body[4] = payload[0];
  }
  Serial.write(FRAME_START);
  Serial.write(body, 4 + payloadLength);
  Serial.write(crc8(body, 4 + payloadLength));
  Serial.write(FRAME_END);
}

void sendTelemetry(uint16_t sequence) {
  uint8_t limitSwitches = 0;
  if (digitalRead(LIMIT_SWITCH_A_PIN) == LOW) {
    limitSwitches |= 0x01;
  }
  if (digitalRead(LIMIT_SWITCH_B_PIN) == LOW) {
    limitSwitches |= 0x02;
  }
  char payload[32];
  const int payloadLength =
      snprintf(payload, sizeof(payload), "{\"limit_switches\":%u}",
               static_cast<unsigned int>(limitSwitches));
  if (payloadLength > 0 && payloadLength < static_cast<int>(sizeof(payload))) {
    sendFrame(TELEMETRY, sequence,
              reinterpret_cast<const uint8_t *>(payload),
              static_cast<uint8_t>(payloadLength));
  }
}

void sendResult(uint8_t response, uint16_t sequence, uint8_t error) {
  if (response == NACK) {
    sendFrame(response, sequence, &error, 1);
  } else {
    sendFrame(response, sequence, nullptr, 0);
  }
}

void detachServo() {
  if (servoAttached) {
    servo.detach();
    servoAttached = false;
  }
  targetAngle = currentAngle;
}

bool hostIsFresh(uint32_t now) {
  return heartbeatSeen && static_cast<uint32_t>(now - lastHeartbeatAt) <
                              HEARTBEAT_TIMEOUT_MS;
}

void beginServoMove(int angle, uint32_t now) {
  if (!servoAttached) {
    servo.attach(SERVO_PIN);
    servoAttached = true;
    currentAngle = SERVO_REST_DEG;
    servo.write(currentAngle);
  }
  moveStartAngle = currentAngle;
  targetAngle = angle;
  moveStartedAt = now;
  lastServoUpdateAt = now;
}

void processCommand(uint8_t command, uint16_t sequence, const uint8_t *payload,
                   uint8_t payloadLength) {
  const uint32_t now = millis();
  uint8_t response = ACK;
  uint8_t error = 0;

  if (command == HEARTBEAT) {
    if (payloadLength != 0) {
      response = NACK;
      error = NACK_BAD_LENGTH;
    } else {
      heartbeatSeen = true;
      watchdogTripped = false;
      lastHeartbeatAt = now;
      sendTelemetry(sequence);
    }
  } else if (command == STOP) {
    if (payloadLength != 0) {
      response = NACK;
      error = NACK_BAD_LENGTH;
    } else {
      detachServo();
    }
  } else if (command == SERVO_SET) {
    if (payloadLength != 1) {
      response = NACK;
      error = NACK_BAD_LENGTH;
    } else if (payload[0] < SERVO_MIN_DEG || payload[0] > SERVO_MAX_DEG) {
      response = NACK;
      error = NACK_OUT_OF_RANGE;
    } else if (!hostIsFresh(now) || watchdogTripped) {
      response = NACK;
      error = NACK_HOST_OFFLINE;
    } else {
      beginServoMove(payload[0], now);
    }
  } else if (command == MOTOR_SET || command == PWM_SET) {
    response = NACK;
    error = NACK_UNKNOWN_COMMAND;
  } else {
    response = NACK;
    error = NACK_UNKNOWN_COMMAND;
  }

  cachedRequest = true;
  cachedSequence = sequence;
  cachedCommand = command;
  cachedPayloadLength = payloadLength;
  cachedPayload = payloadLength == 0 ? 0 : payload[0];
  cachedResponse = response;
  cachedError = error;
  sendResult(response, sequence, error);
}

void processFrame(const uint8_t *frame, uint8_t frameLength) {
  const uint8_t payloadLength = frame[3];
  if (frameLength != static_cast<uint8_t>(6 + payloadLength) ||
      frame[frameLength - 1] != FRAME_END ||
      crc8(frame, 4 + payloadLength) != frame[4 + payloadLength]) {
    return;
  }

  const uint8_t command = frame[0];
  const uint16_t sequence =
      (static_cast<uint16_t>(frame[1]) << 8) | frame[2];
  const uint8_t *payload = payloadLength == 0 ? nullptr : &frame[4];

  if (cachedRequest && sequence == cachedSequence) {
    const bool sameRequest =
        command == cachedCommand && payloadLength == cachedPayloadLength &&
        (payloadLength == 0 || payload[0] == cachedPayload);
    if (sameRequest) {
      sendResult(cachedResponse, sequence, cachedError);
    } else {
      sendResult(NACK, sequence, NACK_SEQUENCE_COLLISION);
    }
    if (command == HEARTBEAT && sameRequest && payloadLength == 0) {
      lastHeartbeatAt = millis();
      heartbeatSeen = true;
      watchdogTripped = false;
    }
    return;
  }

  processCommand(command, sequence, payload, payloadLength);
}

void consumeSerialByte(uint8_t value) {
  if (!rxActive) {
    if (value == FRAME_START) {
      rxActive = true;
      rxLength = 0;
      rxExpectedLength = 0;
    }
    return;
  }

  if (rxLength >= sizeof(rxFrame)) {
    rxActive = false;
    return;
  }
  rxFrame[rxLength++] = value;

  if (rxLength == 4) {
    if (rxFrame[3] > 1) {
      rxActive = false;
      return;
    }
    rxExpectedLength = static_cast<uint8_t>(6 + rxFrame[3]);
  }

  if (rxExpectedLength != 0 && rxLength == rxExpectedLength) {
    processFrame(rxFrame, rxLength);
    rxActive = false;
  }
}

void updateMotion(uint32_t now) {
  if (!servoAttached || currentAngle == targetAngle ||
      static_cast<uint32_t>(now - lastServoUpdateAt) < SERVO_UPDATE_MS) {
    return;
  }
  lastServoUpdateAt = now;
  const uint32_t elapsed = static_cast<uint32_t>(now - moveStartedAt);
  if (elapsed >= SERVO_RAMP_MS) {
    currentAngle = targetAngle;
  } else {
    const int delta = targetAngle - moveStartAngle;
    currentAngle = moveStartAngle +
                   static_cast<int>((delta * static_cast<int32_t>(elapsed)) /
                                    static_cast<int32_t>(SERVO_RAMP_MS));
  }
  servo.write(currentAngle);
}

void checkWatchdog(uint32_t now) {
  if (!watchdogTripped &&
      static_cast<uint32_t>(now - lastHeartbeatAt) >= HEARTBEAT_TIMEOUT_MS) {
    watchdogTripped = true;
    detachServo();
  }
}
}  // namespace

void setup() {
  Serial.begin(115200);
  pinMode(LIMIT_SWITCH_A_PIN, INPUT_PULLUP);
  pinMode(LIMIT_SWITCH_B_PIN, INPUT_PULLUP);
  lastHeartbeatAt = millis();
  servo.detach();
}

void loop() {
  uint8_t bytesRead = 0;
  while (Serial.available() > 0 && bytesRead < SERIAL_BYTES_PER_LOOP) {
    consumeSerialByte(static_cast<uint8_t>(Serial.read()));
    ++bytesRead;
  }
  const uint32_t now = millis();
  checkWatchdog(now);
  updateMotion(now);
}
