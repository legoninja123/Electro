#pragma once
// Hardware input: a microcontroller (ESP32, Arduino...) streams numbers over a serial port; each value becomes a
// named channel, and channels can be mapped onto robot joints (input range -> joint range, smoothing).
//
// One line = one sample. Accepted line formats (mixed freely, '#' lines ignored):
//   pot1:512,pot2:300,btn:1        Arduino Serial Plotter style  (channels "pot1", "pot2", "btn")
//   pot1=512 pot2=300              name=value pairs
//   512 300 1  /  512,300,1        plain numbers                 (channels "ch1", "ch2", "ch3")
//
// Applying a mapping: the joint's position servo gets the value as its command while simulating; while editing,
// the joint's starting pose follows it (so the robot moves in the editor too). Settings: blender_rt_hardware.json.
//
// A gamepad (any controller Windows / GLFW knows: Xbox, PlayStation through Steam or DS4 drivers...) is read every
// frame and gives channels too: pad.lx / pad.ly / pad.rx / pad.ry (sticks, -1..1, up = +), pad.lt / pad.rt
// (triggers, 0..1), pad.a / b / x / y / lb / rb / back / start / up / down / left / right (buttons, 0 / 1). So the same
// mappings drive joints from a gamepad or a sensor board. A mapping in rate mode moves its joint while the channel
// is off centre (a stick: hold it to move the arm, let go and it stays), instead of setting the position.
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

struct App;

namespace hw {

struct Channel {
    std::string key;       // as sent ("pot1", or "ch1" for plain numbers)
    std::string name;      // shown name (user-editable)
    float value = 0.0f;
    float lo = 0.0f, hi = 0.0f;  // range seen since connecting
    bool seen = false;
    double lastTime = 0.0;
};

// The first gamepad's state this frame (axes as GLFW gives them: sticks -1..1 with y down, triggers -1..1).
struct Pad {
    bool present = false;
    std::string name;
    float axes[6] = {0, 0, 0, 0, -1, -1};
    unsigned char buttons[15] = {};
    // left stick x / y (y up), right stick x / y (y up), with a dead zone
    float lx() const;
    float ly() const;
    float rx() const;
    float ry() const;
};

struct Mapping {
    bool enabled = true;
    std::string channel;            // Channel::key
    std::string robot, joint;       // by name (robot ids change between sessions)
    float inMin = 0.0f, inMax = 4095.0f;
    float outMin = -1.5708f, outMax = 1.5708f;  // joint units (rad / m)
    bool invert = false;
    float smoothing = 0.05f;        // time constant (s), 0 = none
    bool learning = false;          // inMin / inMax follow the values seen
    bool rate = false;              // the value (centre of the input range = still) moves the joint, up to rateSpeed
    float rateSpeed = 1.0f;         // joint units per second at full deflection
    // runtime
    float current = 0.0f;
    bool started = false;
    std::string status;             // why it does nothing ("" = working)
};

class Link {
public:
    Link();
    ~Link();
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;

    // ---- connection
    std::vector<std::string> ports;  // COM ports present (plus "Simulated device")
    std::string port;
    int baud = 115200;
    bool dtr = true, rts = false;     // ESP32 auto-reset circuits react to these
    void refreshPorts();
    bool open(std::string& err);
    void close();
    bool connected() const;
    const std::string& status() const { return status_; }
    float linesPerSecond() const { return lps_; }
    const std::deque<std::string>& recentLines() const { return recent_; }

    // ---- data
    std::vector<Channel> channels;
    Channel* findChannel(const std::string& key);
    void feedLine(const std::string& line, double time);  // parse one line (also used by tests)

    // ---- gamepad
    bool gamepad = true;  // read a gamepad into pad.* channels
    Pad pad;

    // ---- robot mapping
    std::vector<Mapping> mappings;
    void apply(App& app, float dt);  // once per frame, before the physics update

    void update(App& app, float dt);  // poll the port / simulated device, then apply
    bool load(const std::string& path);
    bool save(const std::string& path) const;
    void markDirty() { dirty_ = true; }
    bool dirty() const { return dirty_; }
    void clearDirty() { dirty_ = false; }

private:
    void pollGamepad(double time);
    void setChannel(const std::string& key, float v, double time);
    void* handle_ = nullptr;  // HANDLE
    bool simulated_ = false;
    double simTime_ = 0.0, simNext_ = 0.0;
    std::string rx_, status_;
    std::deque<std::string> recent_;
    float lps_ = 0.0f;
    int lineCount_ = 0;
    double lpsTime_ = 0.0;
    bool dirty_ = false;
};

const char* simulatedPortName();

}  // namespace hw
