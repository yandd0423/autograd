//
// Created by JasonYan on 2026/12/20.
//

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "matrix.h"
#include "operator.h"

struct IrisDataset {
  Matrix X;
  Targets y;
};

struct IrisSplit {
  Matrix X_train;
  Targets y_train;
  Matrix X_test;
  Targets y_test;
};

struct StandardScaler {
  std::vector<dtype> mean;
  std::vector<dtype> std;

  void fit(const Matrix &X) {
    const std::size_t n = X.rows();
    const std::size_t d = X.cols();
    assert(n > 0 && d > 0);

    mean.assign(d, 0.0f);
    std.assign(d, 0.0f);

    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < d; ++c) {
        mean[c] += X.data()[r * d + c];
      }
    }
    for (std::size_t c = 0; c < d; ++c) {
      mean[c] /= static_cast<dtype>(n);
    }

    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < d; ++c) {
        const dtype diff = X.data()[r * d + c] - mean[c];
        std[c] += diff * diff;
      }
    }
    for (std::size_t c = 0; c < d; ++c) {
      std[c] = std::sqrt(std[c] / static_cast<dtype>(n));
      if (std[c] < 1e-6f) {
        std[c] = 1.0f;
      }
    }
  }

  Matrix transform(const Matrix &X) const {
    assert(X.cols() == mean.size() && X.cols() == std.size());
    Matrix out(X.rows(), X.cols());
    for (std::size_t r = 0; r < X.rows(); ++r) {
      for (std::size_t c = 0; c < X.cols(); ++c) {
        out.data()[r * X.cols() + c] = (X.data()[r * X.cols() + c] - mean[c]) / std[c];
      }
    }
    return out;
  }
};

namespace {

std::string trim_copy(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\r\n\"");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = s.find_last_not_of(" \t\r\n\"");
  return s.substr(first, last - first + 1);
}

std::size_t parse_iris_label(const std::string &raw_label) {
  static const std::unordered_map<std::string, std::size_t> kLabelMap = {
      {"Iris-setosa", 0},    {"setosa", 0},    {"0", 0}, {"Iris-versicolor", 1}, {"versicolor", 1}, {"1", 1},
      {"Iris-virginica", 2}, {"virginica", 2}, {"2", 2},
  };
  const std::string key = trim_copy(raw_label);
  const auto it = kLabelMap.find(key);
  if (it == kLabelMap.end()) {
    throw std::runtime_error("Unknown Iris label: " + key);
  }
  return it->second;
}

}  // namespace

IrisDataset load_iris_csv(const std::string &path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open Iris CSV: " + path);
  }

  std::vector<dtype> features;
  Targets labels;
  std::string line;
  std::size_t line_no = 0;

  while (std::getline(ifs, line)) {
    ++line_no;
    const std::string trimmed = trim_copy(line);
    if (trimmed.empty()) {
      continue;
    }

    std::stringstream ss(trimmed);
    std::string token;
    std::vector<std::string> cols;
    while (std::getline(ss, token, ',')) {
      cols.push_back(trim_copy(token));
    }

    if (cols.size() < 5) {
      throw std::runtime_error("Invalid CSV row at line " + std::to_string(line_no));
    }

    // 跳过常见表头行（如 Id,SepalLengthCm,...,Species）
    if (line_no == 1) {
      try {
        (void)std::stof(cols[0]);
      } catch (...) {
        continue;
      }
    }

    // 若存在前导 Id 列（6 列），取后 4 列特征 + 最后 1 列标签
    const std::size_t feat_start = (cols.size() >= 6) ? (cols.size() - 5) : 0;
    for (std::size_t i = 0; i < 4; ++i) {
      features.push_back(static_cast<dtype>(std::stof(cols[feat_start + i])));
    }
    labels.push_back(parse_iris_label(cols.back()));
  }

  const std::size_t n = labels.size();
  assert(n > 0 && features.size() == n * 4);
  return IrisDataset{Matrix(std::move(features), n, 4), std::move(labels)};
}

Matrix take_rows(const Matrix &X, const std::vector<std::size_t> &indices) {
  const std::size_t cols = X.cols();
  Matrix out(indices.size(), cols);
  for (std::size_t r = 0; r < indices.size(); ++r) {
    const std::size_t src_r = indices[r];
    assert(src_r < X.rows());
    for (std::size_t c = 0; c < cols; ++c) {
      out.data()[r * cols + c] = X.data()[src_r * cols + c];
    }
  }
  return out;
}

Targets take_targets(const Targets &y, const std::vector<std::size_t> &indices) {
  Targets out;
  out.reserve(indices.size());
  for (std::size_t idx : indices) {
    assert(idx < y.size());
    out.push_back(y[idx]);
  }
  return out;
}

IrisSplit split_iris_dataset(const IrisDataset &data, const double train_ratio = 0.8, const unsigned int seed = 42) {
  const std::size_t n = data.y.size();
  assert(n > 1 && data.X.rows() == n);

  std::vector<std::size_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0);

  std::mt19937 rng(seed);
  std::shuffle(indices.begin(), indices.end(), rng);

  const std::size_t train_n = static_cast<std::size_t>(static_cast<double>(n) * train_ratio);
  assert(train_n > 0 && train_n < n);

  std::vector<std::size_t> train_idx(indices.begin(), indices.begin() + train_n);
  std::vector<std::size_t> test_idx(indices.begin() + train_n, indices.end());

  return IrisSplit{
      take_rows(data.X, train_idx),
      take_targets(data.y, train_idx),
      take_rows(data.X, test_idx),
      take_targets(data.y, test_idx),
  };
}

dtype compute_accuracy(const Matrix &logits, const Targets &targets) {
  const std::size_t n = logits.rows();
  const std::size_t c = logits.cols();
  assert(n == targets.size() && n > 0 && c > 0);

  std::size_t correct = 0;
  for (std::size_t r = 0; r < n; ++r) {
    std::size_t best_col = 0;
    dtype best_val = logits.data()[r * c];
    for (std::size_t col = 1; col < c; ++col) {
      const dtype v = logits.data()[r * c + col];
      if (v > best_val) {
        best_val = v;
        best_col = col;
      }
    }
    if (best_col == targets[r]) {
      ++correct;
    }
  }
  return static_cast<dtype>(correct) / static_cast<dtype>(n);
}

void run_iris_eval_example(const std::string &csv_path) {
  const IrisDataset raw = load_iris_csv(csv_path);

  // std::cout << "data:\n" << raw.X << std::endl;
  // std::cout << "labels:\n";
  // for (const auto v : raw.y)
  //   std::cout << v << " ";
  // std::cout << std::endl;

  IrisSplit split = split_iris_dataset(raw, 0.8, 42);

  StandardScaler scaler;
  scaler.fit(split.X_train);
  const Matrix X_train_norm = scaler.transform(split.X_train);
  const Matrix X_test_norm = scaler.transform(split.X_test);

  // 训练完后做测试集评估（假设 fc1, fc2 已训练好）
  // const auto X_test_op = std::make_shared<Input>(X_test_norm);
  // const auto h1 = relu(fc1.forward(X_test_op));
  // const auto logits = fc2.forward(h1);
  // const dtype acc = compute_accuracy(logits->value(), split.y_test);
  // std::cout << "Test accuracy: " << acc << std::endl;
  (void)X_train_norm;
  (void)X_test_norm;
}

int main(int argc, char *argv[]) { run_iris_eval_example("/Users/jason/MyProject/autograd/example/iris/iris.csv"); }
