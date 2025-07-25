#include <iostream>
#include <string>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <unistd.h>
#include <cmath>
#include <vector>
#include <omp.h>
#include "include/ctrack.hpp"

// needed forr the stb image load/write functions
#define STB_IMAGE_IMPLEMENTATION
#include "include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "include/stb_image_write.h"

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

int paddedImage[padH][padW];
int edgesImage[H][W];

int testPadImage[padH][padW];
int testEdgesImage[H][W];

// Greyscale conversion based on luminosity
void convertToGreyscale(uint8_t* image, uint8_t* greyscale_image) {
    CTRACK;
    #pragma omp parallel for collapse(2) schedule(static)
        for (int x = 0;  x < H; ++x) {
            for (int y= 0; y < W; ++y) {
            int greyScaleIndex = (x * W + y);
            int index = greyScaleIndex * 3;
            greyscale_image[greyScaleIndex]=image[index] * 0.3 + image[index+1] * 0.59 + image[index+2] * 0.11;
        }  
    }
}

/*
Unflatten 1D arrays to 2D arrays. 
First reason is readability and Second reason is faster operations
Fewer multiplicatins inside loops
*/ 
void unflattenArrayToVector(uint8_t* data_array, vector<vector<int>> &image_vector) {
    CTRACK;
    int column_num=image_vector[0].size();
    for (int x=0; x < image_vector.size() ; ++x) { 
        for (int y=0; y < column_num; ++y) {
            int index = (x * column_num + y) ;            
            image_vector[x][y]=data_array[index];
             //cout << to_string(x) << " " << to_string(y) << " " << image_vector[x][y] << endl;
        }
    }  
}

void padImage(vector<vector<int>> &image_vector, int padding) {

}
/*
Create a an array with a padding of 2 at each border.
To be used for the image to be processes by the gauss blur filter.
Vectors would have made the process easier and more elegant,
without the need for 2 different functions but they often
come with speed penalties when they are resized
*/
// void createPadding2Array(int gpad_image[gpadH][gpadW]) {
//     CTRACK;
//     // zero out 2 pixels at each side
//     for (int x=0; x < gpadH; ++x) {
//         gpad_image[x][0] = 0;
//         gpad_image[x][1] = 0;
//         gpad_image[x][gpadW-1] = 0;
//         gpad_image[x][gpadW-2] = 0;
//     }

//     for (int y=0; y < gpadW; ++y) {
//         gpad_image[0][y]=0;
//         gpad_image[1][y]=0;
//         gpad_image[gpadH-1][y]=0;
//         gpad_image[gpadH-2][y]=0;
//     }
// }

// /*
// Insert the greyscale image in an image padded by w pixel 
// at each side, to be processed by the gauss blur filter
// */
// void insertGreyscaleInPaddedArray(int greyscale_image[H][W], int gpad_image[gpadH][gpadW]){
//     CTRACK;
//     for (int x=0; x < H; ++x) {
//         for (int y=0;y<W;++y){
//             gpad_image[x+2][y+2] = greyscale_image[x][y];
//         }
//     }
// }

// /*
// Create an array with a padding of 1 at each border.
// To be used for the image to be processes by the sobel filter.
// Again, vectors would be more elegant and easier.
// */
// void createPadding1Array(int pad_image[padH][padW]) {
//     CTRACK;
//     // zero out 1 pixels at each side
//     for (int x=0; x < padH; ++x) {
//         pad_image[x][0] = 0;
//         pad_image[x][gpadW-1] = 0;
//     }
        
//     for (int y=0; y < padW; ++y) {
//         pad_image[0][y]=0;
//         pad_image[padH-1][y]=0;
//     }
// }

// /*
// Insert the result of the gauss blur filter in an image
// padded by 1 pixel at each side, to be processed by the sobel filter
// */
// void insertGaussBlurInPaddedArray(int gauss_image[H][W], int pad_image[padH][padW]) {
//     CTRACK;
//     for (int x=0; x < H; ++x) {
//         for (int y=0;y<W;++y){
//             pad_image[x+1][y+1] = gauss_image[x][y];
//         }
//     }
// }

// /*
// Convolution functions for 3x3 and 5x5 kernels.
// Again,vectors wold be more elegant and easier without the 
// need for 2 different functions
// */

int convolution(vector<vector<float>> window, vector<vector<float>> kernel, int kernel_dimension) {
    int sum = 0;
    for (int i = 0; i < kernel_dimension; ++i) {
        for (int j = 0; j < kernel_dimension, ++j) {
            sum += window[i][j] * kernel[i][j];
        }
    }
    return sum;

}

// int convolution3x3(float window[3][3], float kernel[3][3]) {
//     CTRACK;
//     int sum=0;
//     for (int i = 0; i < 3 ; ++i){
//         for (int j=0; j < 3 ; ++j){
//             sum  += window[i][j] * kernel[i][j];
//         }
//     }
//     return sum;
// }

// int convolution5x5(float window[5][5], float kernel[5][5]) {
//     CTRACK;
//     int sum=0;
//     for (int i = 0; i < 5 ; ++i){
//         for (int j=0; j < 5 ; ++j){
//             sum  += window[i][j] * kernel[i][j];
//         }
//     }
//     return sum;
// }

void generateGaussKernel(vector<vector<float>> &kernel, int &dimension) {
    float sigma = 1.0;
    int offset = dimension/2;
    double sum = 0.0;

    // Generate 2D gaussian kernel
    for (int i = 0; i < dimension; i++) {
        for (int j = 0; j < dimension; j++) {
            int x = i - offset;
            int y = j - offset;
                double value = exp(-(x*x + y*y) / (2 * sigma * sigma)) / (2 * M_PI * sigma * sigma);
                kernel[i][j] = value;
                sum += value;
            }
        } 
    
    // Normalize kernel
    for (int i = 0; i < dimension; i++) {
        for (int j = 0; j < dimension; j++) {
            kernel[i][j] /= sum;
        }
    }
}
// // Function for a 5x5 gauss kernel with a sigma of 1.0
// void generateGaussKernel(float kernel[5][5]) {
// CTRACK;
// float sigma=1.0;
// int offset = 5 / 2;
// double sum = 0.0;
        
//     // Generate 2D gaussian kernel kernel
//     for (int i = 0; i < 5; i++) {
//         for (int j = 0; j < 5; j++) {
//             int x = i - offset;
//             int y = j - offset;
//                 double value = exp(-(x*x + y*y) / (2 * sigma * sigma)) / (2 * M_PI * sigma * sigma);
//                 kernel[i][j] = value;
//                 sum += value;
//             }
//         } 

//     // Normalize kernel
//     for (int i = 0; i < 5; i++) {
//         for (int j = 0; j < 5; j++) {
//             kernel[i][j] /= sum;
//         }
//     }
// }

// // Smoothing function using gauss blur filter
void gaussBlur(vector<vector<int>> &image_gauss, int dimension) {
    CTRACK;
    vector<vector<float>> kernel (dimension, vector<int> (dimension, 0));
    generateGaussKernel(kernel);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 2; i < image_gauss.size()-2; ++i) {
        for (int j = 2; j < image_gauss[i].size()-2; ++j) {
            vector<vector<float>> window (dimension,vector<float> (dimension, 0));
            int offsetX=-2;
            int offsetY=-2;
            for (int x=0; x < dimension; ++x) {
                for (int y=0; y < dimension ; ++y) {
                    window[x][y] = image_gauss[i+offsetX][j+offsetY];
                    offsetY++;
                }
                offsetX++;
                offsetY=-2;
            }
            image_gauss[i][j] = convolution(window,kernel);
        }
    }
}

// // Smoothing function using gauss blur filter
// void gaussBlur(int gpad_image[gpadH][gpadW], int image_gauss[H][W]) {
//     CTRACK;
//     float kernel[5][5];
//     generateGaussKernel(kernel);

//     #pragma omp parallel for collapse(2) schedule(static)
//     for (int i = 2; i < H - 2; ++i) {
//         for (int j = 2; j < W -2 ; ++j) {
//             float window[5][5];
//             int offsetX=-2;
//             int offsetY=-2;
//             for (int x=0; x < 5; ++x) {
//                 for (int y=0; y < 5 ; ++y) {
//                     window[x][y] = gpad_image[i+offsetX][j+offsetY];
//                     offsetY++;
//                 }
//                 offsetX++;
//                 offsetY=-2;
//             }
//             image_gauss[i][j] = convolution5x5(window,kernel);
//         }
//     }
// }

// /* The Sobel operator function takes as arguments the padded image
// containing the smoothed image after the gaussian blur filter and
// and an array to hold the values of the gradients for the edge map
// */

// void sobel(int pad_image[padH][padW], int edges[H][W]) {
//     CTRACK;
//     // arrays for Gx and Gy
//     int Gx[H][W];
//     int Gy[H][W];

//     // Kernel for both directions
//     float kernelX[3][3] = {{-1, 0, 1},{-2, 0, 2},{-1, 0, 1}};
//     float kernelY[3][3] = {{-1, -2, -1},{0, 0, 0},{1, 2, 1}};

//     #pragma omp parallel for collapse(2) schedule(static)
//     for (int i = 1; i < padH - 1; ++i) {
//         for (int j = 1; j < padW - 1; ++j) {
//             float window[3][3];
//             float sqSum;
//             // Fill the 3x3 window
//             window[0][0] = pad_image[i-1][j-1];
//             window[0][1] = pad_image[i-1][j];
//             window[0][2] = pad_image[i-1][j+1];
//             window[1][0] = pad_image[i][j-1];
//             window[1][1] = pad_image[i][j];
//             window[1][2] = pad_image[i][j+1];
//             window[2][0] = pad_image[i+1][j-1];
//             window[2][1] = pad_image[i+1][j];
//             window[2][2] = pad_image[i+1][j+1];
            
//             // Apply convolution
//             Gx[i-1][j-1] = convolution3x3(window, kernelX);
//             Gy[i-1][j-1] = convolution3x3(window, kernelY);
//             sqSum = Gx[i-1][j-1]*Gx[i-1][j-1] + Gy[i-1][j-1]*Gy[i-1][j-1];
//             edges[i-1][j-1] = sqrt(sqSum);
//             //angle[i-1][j-1] = atan2(Gy[i-1][j-1],Gx[i-1][j-1]);
//         }
//     }
// }

// // Flatten the 2D array so it can be written to file
void flattenVectorToArray(uint8_t* image_data, vector<vector<int>> &image_vector) {
    CTRACK;
    int column_num=image_vector[0].size();
    for (int x=0; x < image_vector.size() ; ++x) { 
        for (int y=0; y < column_num; ++y) {
            int index = (x * column_num + y) ;            
            image_data[index]=image_vector[x][y];
            cout << to_string(x) << " " << to_string(y) << " " << image_vector[x][y] << endl;
        }
    }  
}

// // Test Sobel filter with all zeroes as input
// void testSobelAllZeros(int pad_image[padH][padW], int edges_image[H][W]) {
//     cout << "Test Sobel with all zero inputs..." ;
//     for (int i = 0; i < padH; ++i) {
//         for (int j = 0; j < padW; ++j) {
//             pad_image[i][j] = 0;
//         }
//     }

//     sobel(pad_image,edges_image);
//     int zeroCounter = 0;
//     for (int i = 0; i < H; ++i) {
//         for (int j = 0; j < W; ++j) {
//             if (edges_image[i][j]==0) {
//                 zeroCounter++;
//             }
//         }
//     }
//     if (zeroCounter==W*H) {
//         cout << "PASSED" << endl;
//     }
//     else {
//         cout << endl;
//     }
// }

// // Test Sobel filter with a uniform image
// void testSobelUniform(int pad_image[padH][padW], int edges_image[H][W]) {
//     cout << "Test Sobel with uniform input..." ;
//     for (int i = 0; i < padH; ++i) {
//         for (int j = 0; j < padW; ++j) {
//             pad_image[i][j] = 150;
//         }
//     }

//     sobel(pad_image,edges_image);
//     int zeroCounter = 0;
//     for (int i = 0; i < H; ++i) {
//         for (int j = 0; j < W; ++j) {
//             if (edges_image[i][j]==0) {
//                 zeroCounter++;
//             }
//         }
//     }
//     if (zeroCounter==W*H) {
//         cout << "PASSED" << endl;
//     }
//     else {
//         cout << endl;
//     }
// }

// // Test horizontal edges detection
// void testSobelHorizontal(int pad_image[padH][padW], int edges_image[H][W]) {
//     cout << "Test Sobel  for horizontal edges..." ;
//     for (int i = 0; i < padH/2; ++i) {
//         for (int j = 0; j < padW; ++j) {
//             pad_image[i][j] = 0;
//         }
//     }
//     for (int i = padH/2; i < padH; ++i) {
//         for (int j = 0; j < padW; ++j) {
//             pad_image[i][j] = 255;
//         }
//     }

//     sobel(pad_image,edges_image);
    
//     int mid_row = H/2 - 1;
//     bool edge_detected = false;
    
//     for (int j = 0; j < W-1; ++j) {
//         if (edges_image[mid_row][j] > 0 ){
//             edge_detected = true;
//             break;
//         }
//     }

//     if (edge_detected) {
//         cout << "PASSED" << endl;
//     }
//     else {
//         cout << endl;
//     }
// }

// // Test vertical edges detection
// void testSobelVertical(int pad_image[padH][padW], int edges_image[H][W]) {
//     cout << "Test Sobel  for vertical edges..." ;
//     for (int i = 0; i < padH; ++i) {
//         for (int j = 0; j < padW/2; ++j) {
//             pad_image[i][j] = 0;
//         }

//         for (int j = padW/2; j < padW; ++j) {
//             pad_image[i][j] = 255;
//         }
//     }

//     sobel(pad_image,edges_image);
    
//     bool edge_detection = false;

//     int mid_col = W/2 - 1;
//     bool edge_detected = false;
    
//     for (int i = 0; i < H-1; ++i) {
//         if (edges_image[i][mid_col] > 0) {
//             edge_detected = true;
//             break;
//         }
//     }
    
//     if (edge_detected) {
//         cout << "PASSED" << endl;
//     }
//     else {
//         cout << endl;
//     }
// }

// // Run tests
// void runTests(int pad_image[padH][padW], int edges_image[H][W]) {
//     cout << "Running tests..." << endl;
//     testSobelAllZeros(pad_image, edges_image);
//     testSobelUniform(pad_image, edges_image);
//     testSobelVertical(pad_image, edges_image);
//     testSobelHorizontal(pad_image, edges_image);
// }
    
int main(int argc, char* argv[]) {
    string inputPath(argv[1]);
    string outputPath(argv[2]);

    // Check for the presence of the input file
    fstream f(inputPath);
        if (f.good()) {
            cout << "Input file: " << inputPath << endl;
        }
        else {
            cout << "Input file not found" << endl;
        }
    
    cout << "Output file: " << outputPath << endl;

    // Process the output path
    fs::path pOut = (outputPath.c_str());

    // Extract directory before filename
    string outputDirectory = pOut.remove_filename();

    // If an output directory is given, create it (non-destructive if directory exists)
    if (!outputDirectory.empty()) {
        fs::create_directory(outputDirectory.c_str());
    }

    // Run the tests
    //runTests(testPadImage, testEdgesImage);

    // Load the input file    
    int width, height, channels;
    uint8_t* imageData = stbi_load(inputPath.c_str(), &width, &height, &channels, 3);
    if (imageData == nullptr) {
        std::cerr << "Error loading image: " << inputPath << std::endl;
        return -1;
    }

    // Convert to greyscale
    uint8_t* tempData = new uint8_t[W * H];
    convertToGreyscale(imageData, tempData);

   
    // Unflatten array for ease and speed
    vector<vector<int>> greyscaleImage(height, vector<int> (width, 0));
    unflattenArrayToVector(tempData, greyscaleImage);

    // Flatten edge image data
    flattenVectorToArray(tempData, greyscaleImage);
    stbi_write_png(outputPath.c_str(), W, H, 1, tempData, W);
    // // Create an array with a zero padding of 2
    // int gpaddedImage[gpadH][gpadW];
    // createPadding2Array(gpaddedImage);

    // // Insert the greyscale image in it
    // insertGreyscaleInPaddedArray(greyscaleImage,gpaddedImage);

    // // Create an array to hold the gauss blur image
    // int gaussImage[H][W];
    
    // // Apply gaussian blur filter
    // gaussBlur(gpaddedImage, gaussImage);
   
    // flattenArray(tempData, gaussImage);

    // // Create an array with a zero padding of 1
    // createPadding1Array(paddedImage);

    // // Insert the gaussian blur image in it
    // insertGaussBlurInPaddedArray(gaussImage, paddedImage);

    // // Apply sobel operator
    // sobel(paddedImage, edgesImage);

    // // Flatten edge image data
    // flattenArray(tempData, edgesImage);

    // // Write the file
    // stbi_write_png(outputPath.c_str(), W, H, 1, tempData, W);
    // cout << "Output file written in: " << outputPath << endl;

    // // Clear memory
    // stbi_image_free(imageData);
    // delete[] tempData;

    // Uncomment for benchmarking
    //ctrack::result_print();

    return 0;
}