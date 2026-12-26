#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include <positnn/positnn>
#include "CifarNet_posit.hpp"

struct CifarPrecision {
    using Optimizer = sw::unum::posit<16, 2>;
    using Forward = sw::unum::posit<8, 2>;
    using Backward = Forward;
    using Gradient = Forward;
    using Loss = Optimizer;
};

using O = CifarPrecision::Optimizer;
using F = CifarPrecision::Forward;
using Label = unsigned short;

struct Batch {
    explicit Batch(size_t count) : images({count, 3, 32, 32}), labels(count) {}
    StdTensor<F> images;
    StdTensor<Label> labels;
};

Batch read_batch(std::ifstream& stream, size_t count) {
    constexpr size_t pixels_per_channel = 32 * 32;
    constexpr size_t pixels_per_image = 3 * pixels_per_channel;
    const std::array<float, 3> mean = {0.4914f, 0.4822f, 0.4465f};
    const std::array<float, 3> stddev = {0.247f, 0.243f, 0.261f};
    std::array<unsigned char, 1 + pixels_per_image> record;
    Batch batch(count);
    for (size_t sample = 0; sample < count; ++sample) {
        if (!stream.read(reinterpret_cast<char*>(record.data()), record.size()) || record[0] >= 10) {
            throw std::runtime_error("Invalid or truncated CIFAR-10 binary record");
        }
        batch.labels[sample] = record[0];
        for (size_t pixel = 0; pixel < pixels_per_image; ++pixel) {
            const size_t channel = pixel / pixels_per_channel;
            batch.images[sample * pixels_per_image + pixel] =
                F((record[pixel + 1] / 255.0f - mean[channel]) / stddev[channel]);
        }
    }
    return batch;
}

void check_arithmetic() {
    using P81 = sw::unum::posit<8, 1>;
    std::cout << "Universal Posit(8,1) for 0.9999, 1.0001: "
              << double(P81(0.9999)) << ", " << double(P81(1.0001)) << '\n';

    const F one(1), small(0.03125), minus_one(-1);
    const F rounded_each_add = (one + small) + minus_one;
    Quire<8, 2> accumulated;
    accumulated += one;
    accumulated += small;
    accumulated += minus_one;
    F fused;
    convert(accumulated.to_value(), fused);
    if (!rounded_each_add.iszero() || fused != small) {
        throw std::runtime_error("Unexpected quire result");
    }
    std::cout << "Posit(8,2) sum of 1, 0.03125, -1: rounded each add="
              << double(rounded_each_add) << ", quire=" << double(fused) << '\n';

    MixedTensor<O, F> weights(std::vector<size_t>{1});
    StdTensor<O> gradient(1);
    weights.get_optimizer()[0] = O(1);
    weights.update();
    gradient[0] = O(-1);
    SGD<O> optimizer({Parameter<O>(weights, gradient)}, SGDOptions<O>(1.0f / 1024));
    for (size_t step = 1; step <= 96; ++step) {
        optimizer.step();
        if (step == 1 || step == 96) {
            std::cout << "SGD step " << step << ": optimizer weight="
                      << double(weights.get_optimizer()[0]) << ", forward weight="
                      << double(weights.get_forward()[0]) << '\n';
        }
    }
    if (weights.get_optimizer()[0] != O(1.09375) || weights.get_forward()[0] != F(1.125)) {
        throw std::runtime_error("Unexpected mixed-precision SGD result");
    }
}

void evaluate(CifarNet_posit<CifarPrecision>& model, const Batch& batch, const char* stage) {
    model.eval();
    const auto logits = model.forward(batch.images);
    cross_entropy_loss<O> loss(logits, batch.labels);
    size_t correct = 0;
    for (size_t sample = 0; sample < batch.labels.size(); ++sample) {
        const auto row = logits.begin() + sample * 10;
        const auto predicted = std::max_element(row, row + 10) - row;
        correct += predicted == batch.labels[sample];
    }
    if (!std::isfinite(loss.item<float>())) {
        throw std::runtime_error("Evaluation loss is not finite");
    }
    std::cout << stage << ": test loss=" << loss.item<float>()
              << ", correct=" << correct << '/' << batch.labels.size() << '\n';
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("Pass the path to the PositNN CIFAR-10 dataset directory");
        }
        const std::string dataset(argv[1]);
        std::ifstream train(dataset + "/data_batch_1.bin", std::ios::binary);
        std::ifstream test(dataset + "/test_batch.bin", std::ios::binary);
        if (!train || !test) {
            throw std::runtime_error("Cannot open the CIFAR-10 train/test batch files");
        }

        std::cout << std::setprecision(9) << std::unitbuf;
        check_arithmetic();
        const auto test_batch = read_batch(test, 16);
        CifarNet_posit<CifarPrecision> model(10);
        SGD<O> optimizer(model.parameters(), SGDOptions<O>(1.0f / 16, 0.5f));
        evaluate(model, test_batch, "Before training");
        model.train();
        for (size_t step = 1; step <= 3; ++step) {
            const auto batch = read_batch(train, 4);
            const auto output = model.forward(batch.images);
            cross_entropy_loss<O> loss(output, batch.labels);
            optimizer.zero_grad();
            loss.backward(model);
            optimizer.step();
            if (!std::isfinite(loss.item<float>())) {
                throw std::runtime_error("Training loss is not finite");
            }
            std::cout << "CIFAR-10 training step " << step << ": loss=" << loss.item<float>() << '\n';
        }
        evaluate(model, test_batch, "After training");
        std::cout << "PositNN smoke test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
