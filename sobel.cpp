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

// Greyscale conversion based on luminosity
void convertToGreyscale(uint8_t* image, uint8_t* greyscale_image, int height, int width) {
    CTRACK;
    #pragma omp parallel for collapse(2) schedule(static)
        for (int x = 0;  x < height; ++x) {
            for (int y= 0; y < width; ++y) {
            int greyScaleIndex = (x * width + y);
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
    CTRACK;
    int old_rows = image_vector.size();
    int old_columns = image_vector[0].size();
cout << to_string(image_vector.size()) << " "<< to_string(image_vector[0].size()) <<endl;
    vector<vector<int>> original = image_vector;

    int new_rows = old_rows + padding * 2;
    int new_columns = old_columns + padding * 2;
    image_vector.assign(new_rows, vector<int>(new_columns, 0));

    for (int i = 0; i < old_rows; ++i) {
        for (int j = 0; j < old_columns; ++j) {
            image_vector[i+padding][j+padding] = original[i][j];
        }
    }
    cout << to_string(image_vector.size()) << " "<< to_string(image_vector[0].size()) <<endl;
}

void dePadImage(vector<vector<int>> &image_vector, int padding) {
    CTRACK;
    int old_rows = image_vector.size();
    int old_columns = image_vector[0].size();
    cout << to_string(old_rows) << " " << to_string(old_columns) << endl;
    vector<vector<int>> original = image_vector;

    int new_rows = old_rows + padding * 2;
    int new_columns = old_columns + padding * 2;
    image_vector.assign(new_rows, vector<int>(new_columns, 0));

    for (int i = 0; i < new_rows; ++i) {
        for (int j = 0; j < new_columns; ++j) {
            image_vector[i][j] = original[i+1][j+1];
        }
    }
    cout << to_string(new_rows) << " " << to_string(new_columns) << endl;
}

int convolution(vector<vector<float>> &window, vector<vector<float>> &kernel, int kernel_dimension) {
    CTRACK;
    int sum = 0;
    for (int i = 0; i < kernel_dimension; ++i) {
        for (int j = 0; j < kernel_dimension; ++j) {
            sum += window[i][j] * kernel[i][j];
        }
    }
    return sum;

}

void generateGaussKernel(vector<vector<float>> &kernel, int dimension) {
    CTRACK;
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

// // Smoothing function using gauss blur filter
void gaussBlur(vector<vector<int>> &image_gauss, int dimension) {
    CTRACK;
    vector<vector<float>> kernel (dimension, vector<float> (dimension, 0));
    generateGaussKernel(kernel, dimension);
    int range_minus_two = image_gauss[0].size() - 2;
    vector<vector<float>> window (dimension,vector<float> (dimension, 0));
    cout << to_string(image_gauss.size()) << " "<< to_string(image_gauss[0].size()) <<endl;
    //#pragma omp parallel for schedule(static)
    for (int i = 2; i < image_gauss.size()-2; ++i) {
        // vector<vector<float>> window (dimension,vector<float> (dimension, 0));
        for (int j = 2; j < range_minus_two; ++j) {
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
            image_gauss[i][j] = convolution(window,kernel,dimension);
                    // cout << to_string(i) << " " << to_string(j) << " " << image_gauss[i][j] << endl;
        }
    }
}

// /* The Sobel operator function takes as arguments the padded image
// containing the smoothed image after the gaussian blur filter and
// and an array to hold the values of the gradients for the edge map
// */

void sobel(vector<vector<int>> &image_vector, vector<vector<int>> &edges_vector) {
    CTRACK;
    int h = image_vector.size()-2;
    int w = image_vector[0].size() - 2;
    cout << to_string(image_vector.size()) << " "<< to_string(image_vector[0].size()) <<endl;
    // arrays for Gx and Gy
    int Gx[h][w];
    int Gy[h][w];

    // Kernel for both directions
    vector<vector<float>> kernelX {{-1, 0, 1},{-2, 0, 2},{-1, 0, 1}};
    vector<vector<float>> kernelY {{-1, -2, -1},{0, 0, 0},{1, 2, 1}};

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < h + 1; ++i) {
        for (int j = 1; j < w+1; ++j) {
            vector<vector<float>> window(3, vector<float> (3, 0.0));
            float sqSum;
            // Fill the 3x3 window
            window[0][0] = image_vector[i-1][j-1];
            window[0][1] = image_vector[i-1][j];
            window[0][2] = image_vector[i-1][j+1];
            window[1][0] = image_vector[i][j-1];
            window[1][1] = image_vector[i][j];
            window[1][2] = image_vector[i][j+1];
            window[2][0] = image_vector[i+1][j-1];
            window[2][1] = image_vector[i+1][j];
            window[2][2] = image_vector[i+1][j+1];
            
            // Apply convolution
            Gx[i-1][j-1] = convolution(window, kernelX, 3);
            Gy[i-1][j-1] = convolution(window, kernelY, 3);
            sqSum = Gx[i-1][j-1]*Gx[i-1][j-1] + Gy[i-1][j-1]*Gy[i-1][j-1];
            edges_vector[i-1][j-1] = sqrt(sqSum);
            //cout << to_string(i-1) << " "<< to_string(j-1) <<endl;
            //angle[i-1][j-1] = atan2(Gy[i-1][j-1],Gx[i-1][j-1]);
        }
    }
    cout << to_string(edges_vector.size()) << " "<< to_string(edges_vector[0].size()) <<endl;
}

// // Flatten the 2D array so it can be written to file
void flattenVectorToArray(uint8_t* image_data, vector<vector<int>> &image_vector) {
    CTRACK;
    int column_num=image_vector[0].size();
    for (int x=0; x < image_vector.size() ; ++x) { 
        for (int y=0; y < column_num; ++y) {
            int index = (x * column_num + y) ;            
            image_data[index]=image_vector[x][y];
            //cout << to_string(x) << " " << to_string(y) << " " << image_vector[x][y] << endl;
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
    uint8_t* tempData = new uint8_t[width * height];
    convertToGreyscale(imageData, tempData, height, width);

   
    // Unflatten array for ease and speed
    vector<vector<int>> imageVector(height, vector<int> (width, 0));
    unflattenArrayToVector(tempData, imageVector);
uint8_t* pad2Data = new uint8_t[(width+4) * (height+4)];
uint8_t* pad1Data = new uint8_t[(width+2) * (height+2)];

    padImage(imageVector,2);


   gaussBlur(imageVector, 5);
  

    cout << "TEST" << endl;
    dePadImage(imageVector, -1);
flattenVectorToArray(pad1Data, imageVector);
    stbi_write_png("test2.png", width+2, height+2, 1, pad1Data, width+2);
    vector<vector<int>> edgesVector(height, vector<int> (width, 0));

    sobel(imageVector,edgesVector);
    // Flatten edge image data
    flattenVectorToArray(tempData, edgesVector);
    stbi_write_png(outputPath.c_str(), width, height, 1, tempData, width);
 
    // // Clear memory
    stbi_image_free(imageData);
    delete[] tempData;

    // Uncomment for benchmarking
    ctrack::result_print();

    return 0;
}