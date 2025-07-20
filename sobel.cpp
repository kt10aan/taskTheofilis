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

// Image dimensions
const int H = 512;
const int W = 768;

// Greyscale conversion based on luminosity
void convertToGreyscale(uint8_t* image, uint8_t* greyscale_image) {
    for (int y = H - 1;  y>= 0; --y) {
        for (int x = 0; x < W; ++x) {
            int greyScaleIndex = (y * W + x);
            int index = greyScaleIndex * 3;
            greyscale_image[greyScaleIndex]=image[index] * 0.3 + image[index+1] * 0.59 + image[index+2] * 0.11;
        }  
    }
}


// Unflatten 1D arrays to 2D arrays. First reason is readability and Second reason is faster operations
// Fewer multiplicatins inside loops 
void unflattenDataArray(uint8_t* data_array, int image_array[W][H]) {
    for (int y=0; y < H; ++y) { 
        for (int x=0; x < W; ++x) {
            int index = (y * W + x) ;
            image_array[x][y] = data_array[index];
        }
    }  
}

int convolution3(float window[3][3], float kernel[3][3]){
    int sum=0;
    for (int i = 0; i < 3 ; ++i){
        for (int j=0; j < 3 ; ++j){
            sum  += window[i][j] * kernel[i][j];
        }
    }
}

int convolution5(float window[5][5], float kernel[5][5]){
    int sum=0;
    for (int i = 0; i < 5 ; ++i){
        for (int j=0; j < 5 ; ++j){
            sum  += window[i][j] * kernel[i][j];
        }
    }
}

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

    // Convert to greyscale
    uint8_t* greyScaleData = new uint8_t[W * H];
    convertToGreyscale(imageData, greyScaleData);

    // Unflatten array for ease and speed
    int greyscaleImage[W][H];
    unflattenDataArray(greyScaleData, greyscaleImage);
    
    return 0;
}