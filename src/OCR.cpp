#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

using namespace cv;
using namespace std;

cv::Mat preprocess(const cv::Mat& image, int targetWidth, int targetHeight) {
    // Resize
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(targetWidth, targetHeight));

    // Convert BGR to RGB
    cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);

    // Convert to float, normalize to [0,1]
    resized.convertTo(resized, CV_32F, 1.0 / 255);

    // Normalize channels
    std::vector<cv::Mat> channels(3);
    cv::split(resized, channels);

    channels[0] = (channels[0] - 0.485f) / 0.229f; // R
    channels[1] = (channels[1] - 0.456f) / 0.224f; // G
    channels[2] = (channels[2] - 0.406f) / 0.225f; // B

    cv::merge(channels, resized);

    // Create blob: (1,3,H,W)
    return cv::dnn::blobFromImage(resized);
}

std::vector<cv::RotatedRect> postprocess(const cv::Mat& output, const cv::Size& inputSize, float textThreshold = 0.7f, float linkThreshold = 0.4f, float lowText = 0.4f) {
    // Output shape: 1x2x(H/2)x(W/2)
    int outputHeight = output.size[2];
    int outputWidth = output.size[3];

    // Split channels: text score and link score
    std::vector<cv::Mat> outs(2);
    for (int i = 0; i < 2; ++i) {
        outs[i] = cv::Mat(outputHeight, outputWidth, CV_32F, (void*)(output.ptr<float>(0) + i * outputHeight * outputWidth));
    }

    cv::Mat textScore = outs[0];
    cv::Mat linkScore = outs[1];

    // Threshold maps
    cv::Mat textScoreBinary, linkScoreBinary;
    cv::threshold(textScore, textScoreBinary, textThreshold, 255, cv::THRESH_BINARY);
    cv::threshold(linkScore, linkScoreBinary, linkThreshold, 255, cv::THRESH_BINARY);

    textScoreBinary.convertTo(textScoreBinary, CV_8U);
    linkScoreBinary.convertTo(linkScoreBinary, CV_8U);

    // Combine text and link regions
    cv::Mat combined;
    cv::bitwise_or(textScoreBinary, linkScoreBinary, combined);

    // Connected components
    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(combined, labels, stats, centroids, 8, CV_32S);

    std::vector<cv::RotatedRect> boxes;

    for (int k = 1; k < nLabels; ++k) { // Skip background label 0
        int area = stats.at<int>(k, cv::CC_STAT_AREA);
        if (area < 10) continue; // filter small regions

        // Extract component mask
        cv::Mat componentMask = labels == k;

        // Calculate mean text score in this component
        double meanScore = cv::mean(textScore, componentMask)[0];
        if (meanScore < lowText) continue;

        // Find contours of component
        std::vector<std::vector<cv::Point>> contours;
        componentMask.convertTo(componentMask, CV_8U);
        cv::findContours(componentMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (contours.empty()) continue;

        // Get minAreaRect (rotated rectangle)
        cv::RotatedRect box = cv::minAreaRect(contours[0]);

        // Scale box points back to input image size
        float ratioX = static_cast<float>(inputSize.width) / outputWidth;
        float ratioY = static_cast<float>(inputSize.height) / outputHeight;

        box.center.x *= ratioX;
        box.center.y *= ratioY;
        box.size.width *= ratioX;
        box.size.height *= ratioY;

        boxes.push_back(box);
    }

    return boxes;
}

int main(int argc, char** argv) {
  
    
    string modelPath = "easyocr_detector.onnx";
    //string imagePath = "testocr_1280_736.jpg";
    //string imagePath = "spark_1280_736.png";
    string imagePath = "testocr_1280_736.jpg";
    
    // Load image
    cv::Mat image = cv::imread(imagePath);
    if (image.empty()) {
        cerr << "Failed to load image: " << imagePath << endl;
        return -1;
    }

    // Set input size (must match ONNX model input)
    int inputWidth = 1280;
    int inputHeight = 736;

    // Preprocess image
    cv::Mat inputBlob = preprocess(image, inputWidth, inputHeight);

    // Load model
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    net.setInput(inputBlob);

    // Forward pass
    cv::Mat output = net.forward();

    // Postprocess to get text boxes
    std::vector<cv::RotatedRect> boxes = postprocess(output, cv::Size(inputWidth, inputHeight));

    // Draw boxes on original image (scale to original image size)
    float scaleX = static_cast<float>(image.cols) / inputWidth;
    float scaleY = static_cast<float>(image.rows) / inputHeight;

    for (const auto& box : boxes) {
        cv::Point2f vertices[4];
        box.points(vertices);

        for (int i = 0; i < 4; i++) {
            vertices[i].x *= scaleX;
            vertices[i].y *= scaleY;
        }

        for (int i = 0; i < 4; i++) {
            cv::line(image, vertices[i], vertices[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
        }
    }

    cv::imshow("CRAFT Text Detection", image);
    cv::waitKey(0);

    return 0;
}
