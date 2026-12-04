
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <filesystem>
#include <algorithm>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// ---------- COMMON FUNCTIONS ----------

Mat loadImage(const string& path, bool grayscale = false) {
    Mat image = imread(path, grayscale ? IMREAD_GRAYSCALE : IMREAD_COLOR);

    if (image.empty())
        throw runtime_error("Cannot open image: " + path);

    return image;
}

Mat toGray(const Mat& image) {
    if (image.channels() == 1)
        return image.clone();

    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);
    return gray;
}

Mat createHistogram(const Mat& image) {
    Mat gray = toGray(image);
    Mat hist;

    int histSize = 256;
    int channels[] = {0};
    float range[] = {0, 256};
    const float* ranges[] = {range};

    calcHist(&gray, 1, channels, Mat(),
             hist, 1, &histSize, ranges);

    normalize(hist, hist, 0, 300, NORM_MINMAX);

    Mat result(300, 512, CV_8UC3, Scalar(255, 255, 255));

    for (int i = 1; i < 256; i++) {
        line(result,
             Point(2 * (i - 1), 300 - cvRound(hist.at<float>(i - 1))),
             Point(2 * i, 300 - cvRound(hist.at<float>(i))),
             Scalar(0, 0, 0), 1);
    }

    return result;
}

void saveImage(const Mat& image, const string& name) {
    imwrite(name, image);
    cout << "Saved: " << name << endl;
}

// ---------- TASK 1 ----------

void task1(const Mat& image) {
    cout << "\nTASK 1: Image information and region search\n";

    Mat gray = toGray(image);

    cout << "Width: " << image.cols << endl;
    cout << "Height: " << image.rows << endl;
    cout << "Channels: " << image.channels() << endl;
    cout << "Depth: " << image.depth() << endl;
    cout << "Type: " << image.type() << endl;
    cout << "Total pixels: " << image.total() << endl;

    int b;
    cout << "Enter threshold b (0-255): ";
    cin >> b;

    if (b < 0 || b > 255) {
        cout << "Invalid threshold\n";
        return;
    }

    Mat mask;
    inRange(gray, Scalar(max(0, b - 2)),
            Scalar(min(255, b + 2)), mask);

    Mat labels, stats, centroids;

    int count = connectedComponentsWithStats(
        mask, labels, stats, centroids, 8, CV_32S
    );

    Mat result = Mat::zeros(image.size(), CV_8UC3);
    RNG rng(12345);

    for (int i = 1; i < count; i++) {
        Vec3b color(
            rng.uniform(50, 255),
            rng.uniform(50, 255),
            rng.uniform(50, 255)
        );

        for (int y = 0; y < labels.rows; y++) {
            for (int x = 0; x < labels.cols; x++) {
                if (labels.at<int>(y, x) == i)
                    result.at<Vec3b>(y, x) = color;
            }
        }

        cout << "Region " << i
             << ", area: " << stats.at<int>(i, CC_STAT_AREA)
             << ", x: " << stats.at<int>(i, CC_STAT_LEFT)
             << ", y: " << stats.at<int>(i, CC_STAT_TOP)
             << ", width: " << stats.at<int>(i, CC_STAT_WIDTH)
             << ", height: " << stats.at<int>(i, CC_STAT_HEIGHT)
             << endl;
    }

    cout << "Number of regions: " << count - 1 << endl;

    imshow("Original", image);
    imshow("Selected pixels", mask);
    imshow("Detected regions", result);

    saveImage(mask, "task1_mask.png");
    saveImage(result, "task1_regions.png");

    waitKey(0);
    destroyAllWindows();
}

// ---------- TASK 2 ----------

void task2(const Mat& image) {
    cout << "\nTASK 2: Image transformations\n";

    Mat inverted, gray, rotated, cropped, thresholded;

    bitwise_not(image, inverted);

    gray = toGray(image);

    rotate(image, rotated, ROTATE_90_COUNTERCLOCKWISE);

    Rect roi = selectROI("Select crop area", image);

    if (roi.width <= 0 || roi.height <= 0) {
        cout << "Crop cancelled\n";
        destroyAllWindows();
        return;
    }

    cropped = image(roi).clone();

    Mat grayImage = toGray(image);
    thresholded = image.clone();

    int thresholdValue = 100;

    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            if (grayImage.at<uchar>(y, x) < thresholdValue)
                thresholded.at<Vec3b>(y, x) = Vec3b(0, 0, 0);
        }
    }

    vector<Mat> images = {
        image, inverted, gray, rotated, cropped, thresholded
    };

    vector<string> names = {
        "original", "inverted", "grayscale",
        "rotated", "cropped", "threshold"
    };

    Mat canvas(600, 900, CV_8UC3, Scalar(30, 30, 30));

    for (int i = 0; i < 6; i++) {
        Mat resized;
        resize(images[i], resized, Size(300, 250));

        if (resized.channels() == 1)
            cvtColor(resized, resized, COLOR_GRAY2BGR);

        int row = i / 3;
        int col = i % 3;

        resized.copyTo(canvas(Rect(col * 300, row * 300, 300, 250)));

        putText(canvas, names[i],
                Point(col * 300 + 10, row * 300 + 280),
                FONT_HERSHEY_SIMPLEX, 0.6,
                Scalar(255, 255, 255), 1);

        saveImage(images[i], "task2_" + names[i] + ".png");
    }

    imshow("All transformations", canvas);

    waitKey(0);
    destroyAllWindows();
}

// ---------- TASK 3 ----------

Mat logarithmicTransform(const Mat& src) {
    Mat temp;
    src.convertTo(temp, CV_32F);

    temp += 1;
    log(temp, temp);

    normalize(temp, temp, 0, 255, NORM_MINMAX);
    temp.convertTo(temp, CV_8U);

    return temp;
}

Mat gammaTransform(const Mat& src, double gamma) {
    Mat dst(src.size(), CV_8U);

    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            double r = src.at<uchar>(y, x) / 255.0;
            double s = 255.0 * pow(r, gamma);

            dst.at<uchar>(y, x) = saturate_cast<uchar>(s);
        }
    }

    return dst;
}

Mat linearTransform(const Mat& src) {
    double minValue, maxValue;
    minMaxLoc(src, &minValue, &maxValue);

    if (minValue == maxValue)
        return src.clone();

    Mat dst;

    src.convertTo(dst, CV_8U,
                  255.0 / (maxValue - minValue),
                  -255.0 * minValue / (maxValue - minValue));

    return dst;
}

Mat piecewiseTransform(const Mat& src) {
    Mat dst(src.size(), CV_8U);

    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            int r = src.at<uchar>(y, x);
            double s;

            if (r <= 70)
                s = 30.0 * r / 70.0;
            else if (r <= 180)
                s = 30.0 + (r - 70.0) * 190.0 / 110.0;
            else
                s = 220.0 + (r - 180.0) * 35.0 / 75.0;

            dst.at<uchar>(y, x) = saturate_cast<uchar>(s);
        }
    }

    return dst;
}

void task3(const Mat& image) {
    cout << "\nTASK 3: Brightness transformations\n";

    Mat gray = toGray(image);

    Mat thresholded, logarithmic, gamma, negative, linear, piecewise;

    threshold(gray, thresholded, 128, 255, THRESH_BINARY);

    logarithmic = logarithmicTransform(gray);
    gamma = gammaTransform(gray, 0.5);

    bitwise_not(gray, negative);

    linear = linearTransform(gray);
    piecewise = piecewiseTransform(gray);

    vector<Mat> results = {
        gray, thresholded, logarithmic,
        gamma, negative, linear, piecewise
    };

    vector<string> names = {
        "original", "threshold", "logarithmic",
        "gamma", "negative", "linear", "piecewise"
    };

    Mat canvas(1200, 1200, CV_8UC3, Scalar(30, 30, 30));

    for (int i = 0; i < results.size(); i++) {
        Mat resized;
        resize(results[i], resized, Size(300, 250));
        cvtColor(resized, resized, COLOR_GRAY2BGR);

        int row = i / 3;
        int col = i % 3;

        resized.copyTo(canvas(Rect(col * 400, row * 400, 300, 250)));

        putText(canvas, names[i],
                Point(col * 400, row * 400 + 280),
                FONT_HERSHEY_SIMPLEX, 0.7,
                Scalar(255, 255, 255), 1);

        saveImage(results[i], "task3_" + names[i] + ".png");
    }

    imshow("Brightness transformations", canvas);

    waitKey(0);
    destroyAllWindows();
}

// ---------- TASK 4 ----------

void task4(const Mat& image) {
    cout << "\nTASK 4: Histogram equalization\n";

    Mat gray = toGray(image);
    Mat equalized;

    equalizeHist(gray, equalized);

    Mat histBefore = createHistogram(gray);
    Mat histAfter = createHistogram(equalized);

    imshow("Original", gray);
    imshow("Histogram before", histBefore);
    imshow("Equalized image", equalized);
    imshow("Histogram after", histAfter);

    saveImage(equalized, "task4_equalized.png");
    saveImage(histBefore, "task4_histogram_before.png");
    saveImage(histAfter, "task4_histogram_after.png");

    waitKey(0);
    destroyAllWindows();
}

// ---------- TASK 5 ----------

enum Distribution {
    NORMAL,
    EXPONENTIAL,
    CAUCHY
};

double density(int x, Distribution type) {
    if (type == NORMAL) {
        double mu = 128.0;
        double sigma = 40.0;

        return exp(-pow(x - mu, 2) / (2 * sigma * sigma));
    }

    if (type == EXPONENTIAL) {
        double lambda = 1.0 / 60.0;

        return lambda * exp(-lambda * x);
    }

    double x0 = 128.0;
    double gamma = 30.0;

    return 1.0 / (1.0 + pow((x - x0) / gamma, 2));
}

Mat matchHistogram(const Mat& src, Distribution type) {
    vector<double> sourceCDF(256, 0);
    vector<double> targetCDF(256, 0);

    int histogram[256] = {0};

    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++)
            histogram[src.at<uchar>(y, x)]++;
    }

    double total = src.total();
    double sum = 0;

    for (int i = 0; i < 256; i++) {
        sum += histogram[i];
        sourceCDF[i] = sum / total;
    }

    vector<double> probabilities(256);
    double probabilitySum = 0;

    for (int i = 0; i < 256; i++) {
        probabilities[i] = density(i, type);
        probabilitySum += probabilities[i];
    }

    sum = 0;

    for (int i = 0; i < 256; i++) {
        sum += probabilities[i] / probabilitySum;
        targetCDF[i] = sum;
    }

    uchar mapping[256];

    for (int i = 0; i < 256; i++) {
        int j = 0;

        while (j < 255 && targetCDF[j] < sourceCDF[i])
            j++;

        mapping[i] = static_cast<uchar>(j);
    }

    Mat result(src.size(), CV_8U);

    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            result.at<uchar>(y, x) =
                mapping[src.at<uchar>(y, x)];
        }
    }

    return result;
}

void task5(const Mat& image) {
    cout << "\nTASK 5: Histogram matching\n";

    Mat gray = toGray(image);

    Mat normal = matchHistogram(gray, NORMAL);
    Mat exponential = matchHistogram(gray, EXPONENTIAL);
    Mat cauchy = matchHistogram(gray, CAUCHY);

    imshow("Original", gray);
    imshow("Normal distribution", normal);
    imshow("Exponential distribution", exponential);
    imshow("Cauchy distribution", cauchy);

    imshow("Normal histogram", createHistogram(normal));
    imshow("Exponential histogram", createHistogram(exponential));
    imshow("Cauchy histogram", createHistogram(cauchy));

    saveImage(normal, "task5_normal.png");
    saveImage(exponential, "task5_exponential.png");
    saveImage(cauchy, "task5_cauchy.png");

    waitKey(0);
    destroyAllWindows();
}

// ---------- TASK 6 ----------

void task6(const Mat& image) {
    cout << "\nTASK 6: Bit planes\n";

    Mat gray = toGray(image);

    Mat lsb, msb;

    bitwise_and(gray, Scalar(254), lsb);
    bitwise_and(gray, Scalar(127), msb);

    imshow("Original", gray);
    imshow("LSB zeroed", lsb);
    imshow("MSB zeroed", msb);

    imshow("Original histogram", createHistogram(gray));
    imshow("LSB histogram", createHistogram(lsb));
    imshow("MSB histogram", createHistogram(msb));

    saveImage(lsb, "task6_lsb.png");
    saveImage(msb, "task6_msb.png");

    waitKey(0);
    destroyAllWindows();
}

// ---------- MAIN ----------

int main(int argc, char* argv[]) {
    try {
        string path;

        if (argc >= 2) {
            path = argv[1];
        } else {
            cout << "Enter image path: ";
            getline(cin, path);
        }

        Mat image = loadImage(path);

        while (true) {
            cout << "\n========== IMAGE PROCESSING ==========\n";
            cout << "1. Image information and region search\n";
            cout << "2. Image transformations\n";
            cout << "3. Brightness transformations\n";
            cout << "4. Histogram equalization\n";
            cout << "5. Histogram matching\n";
            cout << "6. Bit planes\n";
            cout << "0. Exit\n";
            cout << "Select task: ";

            int choice;
            if (!(cin >> choice)) {
                cout << "Invalid input\n";
                break;
            }

            switch (choice) {
                case 1:
                    task1(image);
                    break;

                case 2:
                    task2(image);
                    break;

                case 3:
                    task3(image);
                    break;

                case 4:
                    task4(image);
                    break;

                case 5:
                    task5(image);
                    break;

                case 6:
                    task6(image);
                    break;

                case 0:
                    cout << "Program finished\n";
                    return 0;

                default:
                    cout << "Unknown task\n";
            }
        }
    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }

    return 0;
}
