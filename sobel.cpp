#include <iostream>
#include <string>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <unistd.h>
#include <cmath>
#include <vector>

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

//padding +1 dimensions
const int padH = 514;
const int padW = 770;

//padding+2 dimensions (gauss blur)
const int gpadH = 516;
const int gpadW = 772;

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

void createPadding1Array(int pad_image[padW][padH]){
        for (int x=0; x < padW; ++x) {
        
            pad_image[x][0] = 0;
            pad_image[x][gpadW-1] = 0;
        }
        
        for (int y=0; y < padH; ++y) {
            pad_image[0][y]=0;
            pad_image[padH-1][y]=0;
        }
    }

    void createPadding2Array(int pad_image[gpadW][gpadH]){
        for (int x=0; x < gpadW; ++x) {
        
            pad_image[x][0] = 0;
            pad_image[x][1] = 0;
            pad_image[x][gpadW-1] = 0;
            pad_image[x][gpadW-2] = 0;
        }
        
        for (int y=0; y < gpadH; ++y) {
            pad_image[0][y]=0;
            pad_image[1][y]=0;
            pad_image[gpadH-1][y]=0;
            pad_image[gpadH-2][y]=0;
        }
    }

void insertGaussBlurInPaddedArray(int gauss_image[W][H], int pad_image[padW][padH]){

        //CTRACK;
        for (int y=0; y < H; ++y) {
     
            for (int x=0;x<W;++x){

            pad_image[x+1][y+1] = gauss_image[x][y];
            }
        }
    }

void insertGreyscaleInPaddedArray(int greyscale_image[W][H], int pad_image[gpadW][gpadH]){

        //CTRACK;
        for (int y=0; y < H; ++y) {
     
            for (int x=0;x<W;++x){

            pad_image[x+2][y+2] = greyscale_image[x][y];
            }
        }
    }

int convolution3x3(float window[3][3], float kernel[3][3]) {
    int sum=0;
    for (int i = 0; i < 3 ; ++i){
        for (int j=0; j < 3 ; ++j){
            sum  += window[i][j] * kernel[i][j];
        }
    }
    return sum;
}

int convolution5x5(float window[5][5], float kernel[5][5]) {
    int sum=0;
    for (int i = 0; i < 5 ; ++i){
        for (int j=0; j < 5 ; ++j){
            sum  += window[i][j] * kernel[i][j];
        }
    }
    //cout <<"TEST" <<endl;
    return sum;
}


void gaussBlur(int image[W][H], int image_gauss[W][H]) {
   float kernel[5][5] = {
        {2.0f/159.0f, 4.0f/159.0f, 5.0f/159.0f, 4.0f/159.0f, 2.0f/159.0f},
        {4.0f/159.0f, 9.0f/159.0f, 12.0f/159.0f, 9.0f/159.0f, 4.0f/159.0f},
        {5.0f/159.0f, 12.0f/159.0f, 15.0f/159.0f, 12.0f/159.0f, 5.0f/159.0f},
        {4.0f/159.0f, 9.0f/159.0f, 12.0f/159.0f, 9.0f/159.0f, 4.0f/159.0f},
        {2.0f/159.0f, 4.0f/159.0f, 4.0f/159.0f, 4.0f/159.0f, 2.0f/159.0f}
    }; 

    float window[5][5];
    
    // offsets is int(kernel dimension/2)
    int offsetX = -2;
    int offsetY = -2;

    for (int i = 2; i < W - 2; ++i) {
        for (int j = 2; j < H -2 ; ++j) {
            offsetX=-2;
            for (int x=0; x < 5; ++x) {
                for (int y=0; y < 5 ; ++y) {
                    window[x][y] = image[i+offsetX][j+offsetY];
                   // cout << to_string(x) << " " << to_string(y) << " " << to_string(offsetX) << " " << to_string(offsetY) << endl;
                    offsetY++;
                }
                offsetX++;
                offsetY=-2;
            }
            //cout << to_string(i) << " " << to_string(j) << endl;
            image_gauss[i][j] = convolution5x5(window,kernel);
        }
    }

    //fill borders with the same value
    for (int i=0; i<H; ++i) {
        image_gauss[i][0] = image[i][0];
        image_gauss[i][1] = image[i][1];
        image_gauss[i][H-2] = image[i][H-2];
        image_gauss[i][H-1] = image[i][H-1];
    }
    
    for (int j=0; j<W; ++j) {
        image_gauss[0][j] = image[0][j];
        image_gauss[1][j] = image[1][j];
        image_gauss[W-1][j] = image[W-1][j];
        image_gauss[W-2][j] = image[W-2][j];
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
    stbi_write_png("greyscalearray.png", W, H, 1, greyScaleData, W);
    // Unflatten array for ease and speed
    int greyscaleImage[W][H];
    unflattenDataArray(greyScaleData, greyscaleImage);


    return 0;
}