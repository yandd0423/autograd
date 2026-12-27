//
// Created by JasonYan on 2026/12/28.
//

#include "iris.h"
#include "autograd.h"
#include "matrix.h"
#include "module.h"
#include "operator.h"
#include "optimizer.h"

class Model {
  Linear fc1;
  Linear fc2;

 public:
  Model(int in_features, int out_features, int h)
      : fc1(init_weights_he(in_features, h, 42), init_bias_zeros(h)),
        fc2(init_weights_xavier(h, out_features, 43), init_bias_zeros(out_features)) {}

  void train(const Matrix &X, const Targets &y) {
    // 建图：Loss = CE(fc2(ReLU(fc1(X))), targets)
    const auto h = relu(fc1.forward(input(X)));
    const auto logits = fc2.forward(h);
    const auto loss_op = cross_entropy_loss(logits, y);

    AutoGrad autograd(loss_op);

    const dtype lr = 0.1f;
    const int steps = 200;

    dtype initial_loss = 0.0f;
    dtype final_loss = 0.0f;

    for (int step = 0; step < steps; ++step) {
      const dtype loss = static_cast<dtype>(autograd.forward());
      if (step == 0) {
        initial_loss = loss;
      }
      final_loss = loss;

      autograd.backward();

      sgd_step(fc1.W, lr);
      sgd_step(fc1.b, lr);
      sgd_step(fc2.W, lr);
      sgd_step(fc2.b, lr);

      if (step % 40 == 0 || step == steps - 1) {
        std::cout << "step " << step << " | loss: " << loss << std::endl;
      }
    }

    // 最小闭环断言：损失应明显下降
    assert(final_loss < initial_loss * 0.5f);
    std::cout << "initial loss: " << initial_loss << " | final loss: " << final_loss << std::endl;
  }

  Matrix eval(const Matrix &X) const {
    const auto h = relu(fc1.forward(input(X)));
    const auto logits = fc2.forward(h);
    return logits->value();
  }
};

int main(int argc, char *argv[]) {
  auto csv_path = "/Users/jason/MyProject/autograd/example/iris/iris.csv";
  const IrisDataset raw = load_iris_csv(csv_path);

  IrisSplit split = split_iris_dataset(raw, 0.8, 42);

  StandardScaler scaler;
  scaler.fit(split.X_train);  // TODO: rename to norm
  const Matrix X_train = scaler.transform(split.X_train);
  const Matrix X_test = scaler.transform(split.X_test);
  const auto y_train = split.y_train;
  const auto y_test = split.y_test;

  Model model(4, 3, 16);
  model.train(X_train, y_train);

  auto logits = model.eval(X_train);
  auto acc = compute_accuracy(logits, y_train);
  std::cout << "train data acc: " << acc << std::endl;

  logits = model.eval(X_test);
  acc = compute_accuracy(logits, y_test);
  std::cout << "test data acc: " << acc << std::endl;
}
