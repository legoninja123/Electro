#pragma once

#include <string>
#include <vector>

namespace electro {

struct SerialPortInfo {
    std::string path;
    std::string description;
    std::string manufacturer;
    std::string serialNumber;
    std::string vendorId;   ///< lowercase hex, without prefix ("10c4")
    std::string productId;  ///< lowercase hex, without prefix ("ea60")
};

/// Lists the serial ports currently exposed by the OS.
std::vector<SerialPortInfo> enumerateSerialPorts();

/// Blocking-free serial connection used by the serial monitor.
class SerialConnection {
public:
    SerialConnection() = default;
    ~SerialConnection();
    SerialConnection(const SerialConnection&) = delete;
    SerialConnection& operator=(const SerialConnection&) = delete;

    bool open(const std::string& path, int baudRate, std::string& error);
    void close();
    bool isOpen() const;

    /// Reads whatever is buffered, waiting at most `timeoutMs`. Returns bytes read, -1 on error.
    int read(char* buffer, size_t size, int timeoutMs);
    bool write(const std::string& data, std::string& error);

    const std::string& path() const { return path_; }

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::string path_;
};

}  // namespace electro
