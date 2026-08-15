#pragma once

#include <string>
#include <vector>

#include "core/Graph.h"

namespace electro {

struct GeneratedSketch {
    std::string code;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;

    bool ok() const { return errors.empty(); }
};

/// Translates the node graph into an Arduino sketch for the arduino-esp32 core (3.x).
GeneratedSketch generateSketch(const Project& project);

}  // namespace electro
