//
// Created by JasonYan on 2026/12/20.
//

#include "iris.h"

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
