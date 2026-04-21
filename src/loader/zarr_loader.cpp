#include "zarr_loader.h"

#include <cstddef>
#include <fstream>
#include <vector>
#include <cstring>
#include <zlib.h>
#include <stdexcept>
#include <iostream>

std::vector<float>
ZarrLoader::load_float_array(const std::string& folder_path) {
    std::string meta_path = folder_path + "/.zarray";
    std::ifstream meta_file(meta_path);
    if (!meta_file)
        throw std::runtime_error("Failed to open " + meta_path);

    size_t total_size = 0;
    size_t chunk_size = 0;
    std::string line;
    while (std::getline(meta_file, line)) {
        if (line.find("\"shape\"") != std::string::npos) {
            size_t pos = line.find(":");
            size_t end = line.find(",", pos);
            if (end == std::string::npos) end = line.find("}", pos);
            std::string val = line.substr(pos + 1, end - pos - 1);
            total_size = std::stoul(val);
        }
        if (line.find("\"chunks\"") != std::string::npos) {
            size_t pos = line.find(":");
            size_t end = line.find(",", pos);
            if (end == std::string::npos) end = line.find("}", pos);
            std::string val = line.substr(pos + 1, end - pos - 1);
            chunk_size = std::stoul(val);
        }
    }
    meta_file.close();

    if (total_size == 0 || chunk_size == 0)
        throw std::runtime_error("Invalid zarr metadata");

    size_t num_chunks = (total_size + chunk_size - 1) / chunk_size;
    std::vector<float> result(total_size);

    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        size_t offset = chunk_idx * chunk_size;
        if (offset >= total_size) break;

        size_t remaining = total_size - offset;
        size_t logical = std::min(chunk_size, remaining);
        size_t full_bytes = chunk_size * sizeof(float);

        std::string chunk_path = folder_path + "/" + std::to_string(chunk_idx);
        std::ifstream chunk_file(chunk_path, std::ios::binary);

        if (!chunk_file) {
            std::memset(result.data() + offset, 0, logical * sizeof(float));
            continue;
        }

        std::vector<unsigned char> compressed(
            (std::istreambuf_iterator<char>(chunk_file)),
            std::istreambuf_iterator<char>());

        if (compressed.empty()) {
            std::memset(result.data() + offset, 0, logical * sizeof(float));
            continue;
        }

        std::vector<unsigned char> decompressed(full_bytes);
        uLongf dest_len = full_bytes;

        int res = uncompress(decompressed.data(), &dest_len,
                         compressed.data(), compressed.size());

        if (res != Z_OK)
            throw std::runtime_error("Zlib decompression failed at chunk " +
                                   std::to_string(chunk_idx));

        std::memcpy(result.data() + offset, decompressed.data(),
                    logical * sizeof(float));
    }

    return result;
}

std::vector<std::string>
ZarrLoader::load_string_array(const std::string& folder_path) {
    std::string meta_path = folder_path + "/.zarray";
    std::ifstream meta_file(meta_path);
    if (!meta_file)
        throw std::runtime_error("Failed to open " + meta_path);

    size_t total_size = 0;
    size_t chunk_size = 0;
    size_t element_size = 25;
    std::string line;
    while (std::getline(meta_file, line)) {
        if (line.find("\"shape\"") != std::string::npos) {
            size_t pos = line.find(":");
            size_t end = line.find(",", pos);
            if (end == std::string::npos) end = line.find("}", pos);
            std::string val = line.substr(pos + 1, end - pos - 1);
            total_size = std::stoul(val);
        }
        if (line.find("\"chunks\"") != std::string::npos) {
            size_t pos = line.find(":");
            size_t end = line.find(",", pos);
            if (end == std::string::npos) end = line.find("}", pos);
            std::string val = line.substr(pos + 1, end - pos - 1);
            chunk_size = std::stoul(val);
        }
        if (line.find("\"dtype\"") != std::string::npos) {
            size_t pos = line.find(":");
            size_t end = line.find(",", pos);
            if (end == std::string::npos) end = line.find("}", pos);
            std::string dtype = line.substr(pos + 1, end - pos - 1);
            size_t p = dtype.find("S");
            if (p != std::string::npos) {
                element_size = std::stoul(dtype.substr(p + 1));
            }
        }
    }
    meta_file.close();

    if (total_size == 0 || chunk_size == 0)
        throw std::runtime_error("Invalid zarr metadata");

    size_t num_chunks = (total_size + chunk_size - 1) / chunk_size;
    std::vector<std::string> result(total_size);

    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        size_t offset = chunk_idx * chunk_size;
        if (offset >= total_size) break;

        size_t remaining = total_size - offset;
        size_t logical = std::min(chunk_size, remaining);
        size_t full_bytes = chunk_size * element_size;

        std::string chunk_path = folder_path + "/" + std::to_string(chunk_idx);
        std::ifstream chunk_file(chunk_path, std::ios::binary);

        if (!chunk_file) {
            for (size_t i = 0; i < logical; ++i)
                result[offset + i] = "";
            continue;
        }

        std::vector<unsigned char> compressed(
            (std::istreambuf_iterator<char>(chunk_file)),
            std::istreambuf_iterator<char>());

        if (compressed.empty()) {
            for (size_t i = 0; i < logical; ++i)
                result[offset + i] = "";
            continue;
        }

        std::vector<unsigned char> decompressed(full_bytes);
        uLongf dest_len = full_bytes;

        int res = uncompress(decompressed.data(), &dest_len,
                         compressed.data(), compressed.size());

        if (res != Z_OK)
            throw std::runtime_error("Zlib decompression failed at chunk " +
                                   std::to_string(chunk_idx));

        for (size_t i = 0; i < logical; ++i) {
            const char* ptr = reinterpret_cast<const char*>(
                decompressed.data() + i * element_size);
            std::string s(ptr, element_size);
            size_t null_pos = s.find('\0');
            if (null_pos != std::string::npos)
                s.resize(null_pos);
            result[offset + i] = s;
        }
    }

    return result;
}