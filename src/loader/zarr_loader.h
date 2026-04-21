#pragma once
#include <cstdint>
#include <string>
#include <vector>

class ZarrLoader {
public:
    static std::vector<float>
    load_float_array(const std::string& folder_path);

    static std::vector<std::string>
    load_string_array(const std::string& folder_path);
};