
import serial
import time

# Kết nối UART với STM32
ser = serial.Serial(
    port='/dev/serial0',
    baudrate=115200,
    bytesize=serial.EIGHTBITS,
    parity=serial.PARITY_NONE,
    stopbits=serial.STOPBITS_ONE,
    timeout=1
)

# Mã điều khiển: mỗi mã gồm 2 byte
commands = {
    'E': bytes.fromhex('E0 34'),  # Quay thuận
    'F': bytes.fromhex('FA 59'),  # Quay ngược
    'G': bytes.fromhex('14 DB'),  # Tăng tốc
    'H': bytes.fromhex('2A 33')   # Giảm tốc
}

while True:
    cmd = input("Nhap E/F/G/H (Q de thoat): ").upper()

    if cmd == 'Q':
        break

    if cmd in commands:
        ser.write(commands[cmd])
        ser.flush()
        print("Da gui:", commands[cmd].hex(' ').upper())
    else:
        print("Lenh khong hop le")

ser.close()
