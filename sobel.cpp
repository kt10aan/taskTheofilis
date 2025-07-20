#include <iostream>
#include <string>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <unistd.h>

// needed forr the stb image load/write functions
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    string inputFile(argv[1]);

    // Check for the presence of the file
    fstream f(inputFile);
        if (f.good()) {
            cout << "Input file: " << inputFile << endl;
        }
        else {
            cout << "Input file not found" << endl;
        }
       
    // Load the input file    
    int width, height, channels;
    uint8_t* imageData = stbi_load(inputFile.c_str(), &width, &height, &channels, 3);
    if (imageData == nullptr) {
        std::cerr << "Error loading image: " << inputFile << std::endl;
        return -1;
    }
    return 0;
}