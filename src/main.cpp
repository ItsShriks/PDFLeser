#include <cstdlib>
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;

int main() {
    // Directory paths
    std::string input_dir = "dataset";
    std::string output_dir = "output";

    // Ensure output directory exists
    fs::create_directories(output_dir);

    // Process all PDFs in input_dir
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (entry.path().extension() == ".pdf") {
            std::string input_pdf = entry.path().string();
            std::string output_pdf = output_dir + "/ocr_fast_" + entry.path().filename().string();

            // Fast OCRmyPDF command
            std::string command = "ocrmypdf "
                                  "--skip-text "      // Skip pages that already have text
                                  "--image-dpi 300 "  // Limit DPI to speed up rasterization
                                  "--jobs 4 "         // Parallelize (adjust according to CPU cores)
                                  "--force-ocr "      // Force OCR anyway if needed
                                  "--output-type pdf " // Avoid PDF/A conversion for speed
                                  "\"" + input_pdf + "\" \"" + output_pdf + "\"";

            std::cout << "Processing: " << input_pdf << std::endl;
            int ret = std::system(command.c_str());
            if (ret == 0) {
                std::cout << "✅ OCR complete: " << output_pdf << std::endl;
            } else {
                std::cout << "❌ OCR failed for: " << input_pdf << std::endl;
            }
        }
    }

    return 0;
}
