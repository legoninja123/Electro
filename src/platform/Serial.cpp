#include "platform/Serial.h"

#include <algorithm>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#include <setupapi.h>
#include <devguid.h>
#include <cstdio>
#else
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>
#include <fstream>
#endif

namespace electro {
namespace {

[[maybe_unused]] std::string lowerHex(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

[[maybe_unused]] std::string trim(const std::string& value) {
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

#ifndef _WIN32

std::string readSysFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) return {};
    std::string value;
    std::getline(file, value);
    return trim(value);
}

/// Walks up the sysfs device chain until the USB device node exposing idVendor.
std::string findUsbAttribute(std::string deviceDir, const std::string& attribute) {
    for (int depth = 0; depth < 6 && !deviceDir.empty(); ++depth) {
        const std::string value = readSysFile(deviceDir + "/" + attribute);
        if (!value.empty()) return value;
        const auto slash = deviceDir.find_last_of('/');
        if (slash == std::string::npos) break;
        deviceDir = deviceDir.substr(0, slash);
    }
    return {};
}

std::vector<SerialPortInfo> enumerateLinux() {
    std::vector<SerialPortInfo> ports;
    DIR* dir = opendir("/sys/class/tty");
    if (dir == nullptr) return ports;
    while (dirent* entry = readdir(dir)) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        const std::string base = "/sys/class/tty/" + name;
        char resolved[4096];
        const ssize_t length = ::readlink((base + "/device").c_str(), resolved, sizeof(resolved) - 1);
        if (length <= 0) continue;
        resolved[length] = '\0';
        std::string deviceDir = resolved;
        if (deviceDir.rfind("../", 0) == 0 || deviceDir.front() != '/') {
            deviceDir = base + "/" + deviceDir;
        }

        SerialPortInfo info;
        info.path = "/dev/" + name;
        info.vendorId = lowerHex(findUsbAttribute(deviceDir, "idVendor"));
        info.productId = lowerHex(findUsbAttribute(deviceDir, "idProduct"));
        info.manufacturer = findUsbAttribute(deviceDir, "manufacturer");
        info.serialNumber = findUsbAttribute(deviceDir, "serial");
        info.description = findUsbAttribute(deviceDir, "product");
        // Only USB serial adapters are interesting; skip virtual consoles and UARTs.
        if (info.vendorId.empty()) continue;
        struct stat st {};
        if (::stat(info.path.c_str(), &st) != 0) continue;
        ports.push_back(info);
    }
    closedir(dir);

    // macOS style callout devices, harmless on Linux where the directory is absent.
    if (DIR* devDir = opendir("/dev")) {
        while (dirent* entry = readdir(devDir)) {
            const std::string name = entry->d_name;
            if (name.rfind("cu.", 0) != 0) continue;
            if (name.find("usbserial") == std::string::npos && name.find("usbmodem") == std::string::npos &&
                name.find("SLAB") == std::string::npos && name.find("wchusb") == std::string::npos) {
                continue;
            }
            SerialPortInfo info;
            info.path = "/dev/" + name;
            info.description = "USB serial device";
            ports.push_back(info);
        }
        closedir(devDir);
    }

    std::sort(ports.begin(), ports.end(),
              [](const SerialPortInfo& a, const SerialPortInfo& b) { return a.path < b.path; });
    return ports;
}

speed_t baudConstant(int baudRate) {
    switch (baudRate) {
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        case 460800: return B460800;
        case 921600: return B921600;
        default: return B115200;
    }
}

#else

std::string wideToUtf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(size > 0 ? size - 1 : 0), '\0');
    if (size > 0) WideCharToMultiByte(CP_UTF8, 0, value.c_str(), -1, out.data(), size, nullptr, nullptr);
    return out;
}

std::vector<SerialPortInfo> enumerateWindows() {
    std::vector<SerialPortInfo> ports;
    HDEVINFO devices = SetupDiGetClassDevsW(&GUID_DEVCLASS_PORTS, nullptr, nullptr, DIGCF_PRESENT);
    if (devices == INVALID_HANDLE_VALUE) return ports;

    SP_DEVINFO_DATA data{};
    data.cbSize = sizeof(data);
    for (DWORD index = 0; SetupDiEnumDeviceInfo(devices, index, &data); ++index) {
        wchar_t portName[256] = {};
        HKEY key = SetupDiOpenDevRegKey(devices, &data, DICS_FLAG_GLOBAL, 0, DIREG_DEV, KEY_READ);
        if (key == INVALID_HANDLE_VALUE) continue;
        DWORD size = sizeof(portName);
        DWORD type = 0;
        const LONG status = RegQueryValueExW(key, L"PortName", nullptr, &type,
                                             reinterpret_cast<LPBYTE>(portName), &size);
        RegCloseKey(key);
        if (status != ERROR_SUCCESS) continue;

        SerialPortInfo info;
        info.path = wideToUtf8(portName);
        if (info.path.rfind("COM", 0) != 0) continue;

        wchar_t buffer[512] = {};
        if (SetupDiGetDeviceRegistryPropertyW(devices, &data, SPDRP_FRIENDLYNAME, nullptr,
                                              reinterpret_cast<PBYTE>(buffer), sizeof(buffer), nullptr)) {
            info.description = wideToUtf8(buffer);
        }
        if (SetupDiGetDeviceRegistryPropertyW(devices, &data, SPDRP_MFG, nullptr,
                                              reinterpret_cast<PBYTE>(buffer), sizeof(buffer), nullptr)) {
            info.manufacturer = wideToUtf8(buffer);
        }

        wchar_t instanceId[512] = {};
        if (SetupDiGetDeviceInstanceIdW(devices, &data, instanceId, sizeof(instanceId) / sizeof(wchar_t),
                                        nullptr)) {
            const std::string id = wideToUtf8(instanceId);
            unsigned vid = 0;
            unsigned pid = 0;
            const auto vidPos = id.find("VID_");
            const auto pidPos = id.find("PID_");
            if (vidPos != std::string::npos && std::sscanf(id.c_str() + vidPos + 4, "%4x", &vid) == 1) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "%04x", vid);
                info.vendorId = hex;
            }
            if (pidPos != std::string::npos && std::sscanf(id.c_str() + pidPos + 4, "%4x", &pid) == 1) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "%04x", pid);
                info.productId = hex;
            }
            const auto lastSlash = id.find_last_of('\\');
            if (lastSlash != std::string::npos) info.serialNumber = id.substr(lastSlash + 1);
        }
        ports.push_back(info);
    }
    SetupDiDestroyDeviceInfoList(devices);
    std::sort(ports.begin(), ports.end(),
              [](const SerialPortInfo& a, const SerialPortInfo& b) { return a.path < b.path; });
    return ports;
}

#endif

}  // namespace

std::vector<SerialPortInfo> enumerateSerialPorts() {
#ifdef _WIN32
    return enumerateWindows();
#else
    return enumerateLinux();
#endif
}

SerialConnection::~SerialConnection() { close(); }

#ifdef _WIN32

bool SerialConnection::open(const std::string& path, int baudRate, std::string& error) {
    close();
    const std::string devicePath = path.rfind("\\\\.\\", 0) == 0 ? path : "\\\\.\\" + path;
    HANDLE handle = CreateFileA(devicePath.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0,
                                nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        error = "Cannot open " + path + " (in use by another program?)";
        return false;
    }

    DCB dcb{};
    dcb.DCBlength = sizeof(dcb);
    if (!GetCommState(handle, &dcb)) {
        CloseHandle(handle);
        error = "Cannot read serial state of " + path;
        return false;
    }
    dcb.BaudRate = static_cast<DWORD>(baudRate);
    dcb.ByteSize = 8;
    dcb.StopBits = ONESTOPBIT;
    dcb.Parity = NOPARITY;
    dcb.fDtrControl = DTR_CONTROL_DISABLE;
    dcb.fRtsControl = RTS_CONTROL_DISABLE;
    if (!SetCommState(handle, &dcb)) {
        CloseHandle(handle);
        error = "Cannot configure " + path;
        return false;
    }

    COMMTIMEOUTS timeouts{};
    timeouts.ReadIntervalTimeout = MAXDWORD;
    timeouts.ReadTotalTimeoutConstant = 50;
    timeouts.WriteTotalTimeoutConstant = 200;
    SetCommTimeouts(handle, &timeouts);

    handle_ = handle;
    path_ = path;
    return true;
}

void SerialConnection::close() {
    if (handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    path_.clear();
}

bool SerialConnection::isOpen() const { return handle_ != nullptr; }

int SerialConnection::read(char* buffer, size_t size, int timeoutMs) {
    if (!isOpen()) return -1;
    COMMTIMEOUTS timeouts{};
    timeouts.ReadIntervalTimeout = MAXDWORD;
    timeouts.ReadTotalTimeoutConstant = static_cast<DWORD>(timeoutMs);
    SetCommTimeouts(static_cast<HANDLE>(handle_), &timeouts);
    DWORD read = 0;
    if (!ReadFile(static_cast<HANDLE>(handle_), buffer, static_cast<DWORD>(size), &read, nullptr)) return -1;
    return static_cast<int>(read);
}

bool SerialConnection::write(const std::string& data, std::string& error) {
    if (!isOpen()) {
        error = "Port is closed";
        return false;
    }
    DWORD written = 0;
    if (!WriteFile(static_cast<HANDLE>(handle_), data.data(), static_cast<DWORD>(data.size()), &written, nullptr)) {
        error = "Write failed";
        return false;
    }
    return true;
}

#else

bool SerialConnection::open(const std::string& path, int baudRate, std::string& error) {
    close();
    const int fd = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        error = "Cannot open " + path + ": " + std::strerror(errno);
        return false;
    }

    termios options{};
    if (::tcgetattr(fd, &options) != 0) {
        ::close(fd);
        error = "Cannot read serial state of " + path;
        return false;
    }
    ::cfmakeraw(&options);
    const speed_t speed = baudConstant(baudRate);
    ::cfsetispeed(&options, speed);
    ::cfsetospeed(&options, speed);
    options.c_cflag |= (CLOCAL | CREAD);
    options.c_cflag &= ~static_cast<tcflag_t>(CRTSCTS);
    options.c_cflag &= ~static_cast<tcflag_t>(PARENB);
    options.c_cflag &= ~static_cast<tcflag_t>(CSTOPB);
    options.c_cc[VMIN] = 0;
    options.c_cc[VTIME] = 0;
    if (::tcsetattr(fd, TCSANOW, &options) != 0) {
        ::close(fd);
        error = "Cannot configure " + path;
        return false;
    }

    fd_ = fd;
    path_ = path;
    return true;
}

void SerialConnection::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    path_.clear();
}

bool SerialConnection::isOpen() const { return fd_ >= 0; }

int SerialConnection::read(char* buffer, size_t size, int timeoutMs) {
    if (!isOpen()) return -1;
    fd_set readSet;
    FD_ZERO(&readSet);
    FD_SET(fd_, &readSet);
    timeval timeout{};
    timeout.tv_sec = timeoutMs / 1000;
    timeout.tv_usec = (timeoutMs % 1000) * 1000;
    const int ready = ::select(fd_ + 1, &readSet, nullptr, nullptr, &timeout);
    if (ready < 0) return errno == EINTR ? 0 : -1;
    if (ready == 0) return 0;
    const ssize_t count = ::read(fd_, buffer, size);
    if (count < 0) return (errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : -1;
    return static_cast<int>(count);
}

bool SerialConnection::write(const std::string& data, std::string& error) {
    if (!isOpen()) {
        error = "Port is closed";
        return false;
    }
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t count = ::write(fd_, data.data() + written, data.size() - written);
        if (count < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            error = std::strerror(errno);
            return false;
        }
        written += static_cast<size_t>(count);
    }
    return true;
}

#endif

}  // namespace electro
