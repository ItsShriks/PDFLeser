#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

using namespace cv;
using namespace cv::dnn;
using namespace std;

// Load vocab from vocab.txt
vector<string> loadVocab(const string& path)
{
    vector<string> vocab;
    ifstream file(path);
    if (!file.is_open())
    {
        cerr << "Cannot open vocab file!" << endl;
        return vocab;
    }

    string line;
    vector<pair<int, string>> temp;
    while (getline(file, line))
    {
        if (line.empty()) continue;
        int idx = stoi(line.substr(0, line.find(' ')));
        string ch = line.substr(line.find(' ') + 1);
        temp.push_back({ idx, ch });
    }

    // Sort by index
    sort(temp.begin(), temp.end());
    for (auto& p : temp)
        vocab.push_back(p.second);

    // Add CTC blank at the end
    vocab.push_back("");  // blank
    return vocab;
}

// CTC decoding for VGG-CTC output

string decodeText(const Mat& outputBlob, const vector<string>& vocab)
{
    // Determine dimensions
    int seqLen = outputBlob.size[2];
    int numClasses = outputBlob.size[1];

    // Prepare a 2D scores matrix (seqLen x numClasses)
    Mat scores(seqLen, numClasses, CV_32F);

    if (outputBlob.dims == 4)
    {
        // 4D: (1, numClasses, seqLen, 1)
        for (int t = 0; t < seqLen; ++t)
        {
            for (int c = 0; c < numClasses; ++c)
            {
                const float* ptr = outputBlob.ptr<float>(0, c);
                scores.at<float>(t, c) = ptr[t];  // access safely
            }
        }
    }
    else if (outputBlob.dims == 3)
    {
        // 3D: (1, numClasses, seqLen)
        for (int t = 0; t < seqLen; ++t)
        {
            for (int c = 0; c < numClasses; ++c)
            {
                const float* ptr = outputBlob.ptr<float>(0, c);
                scores.at<float>(t, c) = ptr[t];
            }
        }
    }
    else
    {
        cerr << "Unexpected CRNN output shape!" << endl;
        return "";
    }

    // CTC decoding
    string result = "";
    int prev_class = -1;
    for (int t = 0; t < scores.rows; ++t)
    {
        Point classIdPoint;
        double maxVal;
        minMaxLoc(scores.row(t), nullptr, &maxVal, nullptr, &classIdPoint);
        int class_idx = classIdPoint.x;

        if (class_idx != prev_class && class_idx != (vocab.size() - 1))  // ignore blanks
            result += vocab[class_idx];

        prev_class = class_idx;
    }

    return result;
}


int main(int argc, char** argv)
{
    //if (argc < 4)
    //{
    //    cout << "Usage: ./ocr_vgg_ctc <image_file> <crnn_model.onnx> <vocab.txt>" << endl;
    //    return -1;
    //}

    string imagePath = "C:\\NavilanSolutions\\ProjectRepos\\OpenCV_HW\\OpenCV_HW\\test_0.png";
    string modelPath = "C:\\NavilanSolutions\\ProjectRepos\\OpenCV_HW\\OpenCV_HW\\new_crnn.onnx";
    string vocabPath = "C:\\NavilanSolutions\\ProjectRepos\\OpenCV_HW\\OpenCV_HW\\vocab.txt";
    if (argc >= 4)
    {
        imagePath = argv[1];
        modelPath = argv[2];
        vocabPath = argv[3];
    }
    // Load image
    Mat image = imread(imagePath);
    if (image.empty())
    {
        cerr << "Cannot read image: " << imagePath << endl;
        return -1;
    }
    cout << "Image loaded: " << image.cols << " x " << image.rows << endl;

    // Load vocab
    vector<string> vocab = loadVocab(vocabPath);
    cout << "Vocab size: " << vocab.size() << endl;

    // Load CRNN model
    Net recognizer = readNet(modelPath);
    if (recognizer.empty())
    {
        cerr << "Cannot load model: " << modelPath << endl;
        return -1;
    }
    cout << "Model loaded successfully." << endl;

    // Preprocess image: resize to height 32, keep aspect ratio
    int targetH = 32;
    int targetW = int(image.cols * targetH / (float)image.rows);
    Mat gray, resized;
    cvtColor(image, gray, COLOR_BGR2GRAY); // Convert to grayscale
    resize(gray, resized, Size(targetW, targetH));
    cout << "Resized image: " << resized.cols << " x " << resized.rows << endl;

    // Convert to blob (1,3,H,W) normalized to [0,1]
    Mat blob = blobFromImage(resized, 1.0 / 255.0, Size(targetW, targetH), Scalar(0, 0, 0), true, false);
    recognizer.setInput(blob);

    // Forward pass
    Mat output = recognizer.forward();
    cout << "Forward pass done. Output dims: ";
    for (int i = 0; i < output.dims; ++i)
        cout << output.size[i] << " ";
    cout << endl;

    // Decode output
    string text = decodeText(output, vocab);
    cout << "Recognized text: " << text << endl;

    return 0;
}
