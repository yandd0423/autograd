//
// Created by JasonYan on 2026/12/20.
//

#include "autograd.h"

dtype max_abs_diff(const Matrix &a, const Matrix &b) {
  assert(a.rows() == b.rows() && a.cols() == b.cols());
  dtype max_diff = 0.0f;
  for (std::size_t i = 0; i < a.data().size(); ++i) {
    max_diff = std::max(max_diff, std::abs(a.data()[i] - b.data()[i]));
  }
  return max_diff;
}

Matrix finite_diff_matrix(AutoGrad &autograd, const std::shared_ptr<Input> &target, const dtype eps = 1e-2f) {
  Matrix base = target->value();
  Matrix grad_fd(base.rows(), base.cols());

  for (std::size_t i = 0; i < base.data().size(); ++i) {
    const dtype orig = base.data()[i];

    Matrix plus_m = base;
    plus_m.data()[i] = orig + eps;
    target->set_value(plus_m);
    const dtype f_plus = static_cast<dtype>(autograd.forward());

    Matrix minus_m = base;
    minus_m.data()[i] = orig - eps;
    target->set_value(minus_m);
    const dtype f_minus = static_cast<dtype>(autograd.forward());

    // 恢复当前参数，避免扰动残留
    target->set_value(base);
    grad_fd.data()[i] = (f_plus - f_minus) / (static_cast<dtype>(2) * eps);
  }

  autograd.forward();
  return grad_fd;
}

void check_linear_relu_ce_grad() {
  const std::size_t N = 3;
  const std::size_t D = 4;
  const std::size_t C = 5;

  Matrix x_init(std::vector<dtype>{0.4f, -0.7f, 1.2f, -0.3f, -0.8f, 0.5f, -1.1f, 0.9f, 0.2f, 0.6f, -0.4f, -0.6f}, N, D);
  Matrix w_init(std::vector<dtype>{-0.5f, 0.8f, -0.2f, 0.4f,  0.1f,  0.6f, -0.9f, 0.3f,  -0.7f, 0.5f,
                                   -0.3f, 0.2f, 0.7f,  -0.1f, -0.4f, 0.9f, -0.6f, -0.5f, 0.8f,  -0.2f},
                D, C);
  Matrix b_init(std::vector<dtype>{0.15f, -0.25f, 0.35f, -0.1f, 0.05f}, 1, C);

  const auto X = std::make_shared<Input>(x_init);
  Linear linear(w_init, b_init);
  const Targets targets{0, 2, 4};

  const auto H = linear.forward(X);
  const auto A = relu(H);
  const auto Loss = cross_entropy_loss(A, targets);

  AutoGrad autograd(Loss);

  // 1. 解析梯度
  const dtype loss_val = static_cast<dtype>(autograd.forward());
  autograd.backward();
  const Matrix gx_ad = X->grad();
  const Matrix gw_ad = linear.W->grad();
  const Matrix gb_ad = linear.b->grad();

  // 2. 数值梯度（中心差分）
  const Matrix gx_fd = finite_diff_matrix(autograd, X, 1e-2f);
  const Matrix gw_fd = finite_diff_matrix(autograd, linear.W, 1e-2f);
  const Matrix gb_fd = finite_diff_matrix(autograd, linear.b, 1e-2f);

  // 3. 恢复基准参数并重新反传
  X->set_value(x_init);
  linear.W->set_value(w_init);
  linear.b->set_value(b_init);
  autograd.forward();
  autograd.backward();

  const dtype err_x = max_abs_diff(gx_ad, gx_fd);
  const dtype err_w = max_abs_diff(gw_ad, gw_fd);
  const dtype err_b = max_abs_diff(gb_ad, gb_fd);

  std::cout << "Loss: " << loss_val << " | err(X): " << err_x << " | err(W): " << err_w << " | err(b): " << err_b
            << std::endl;

  assert(approx_equal(err_x, 0.0f, 1e-2f, 1e-2f));
  assert(approx_equal(err_w, 0.0f, 1e-2f, 1e-2f));
  assert(approx_equal(err_b, 0.0f, 1e-2f, 1e-2f));
}

void check_matmul_relu_ce_grad() {
  const std::size_t N = 3;
  const std::size_t D = 4;
  const std::size_t C = 5;

  Matrix x_init(std::vector<dtype>{0.4f, -0.7f, 1.2f, -0.3f, -0.8f, 0.5f, -1.1f, 0.9f, 0.2f, 0.6f, -0.4f, -0.6f}, N, D);
  Matrix w_init(std::vector<dtype>{-0.5f, 0.8f, -0.2f, 0.4f,  0.1f,  0.6f, -0.9f, 0.3f,  -0.7f, 0.5f,
                                   -0.3f, 0.2f, 0.7f,  -0.1f, -0.4f, 0.9f, -0.6f, -0.5f, 0.8f,  -0.2f},
                D, C);

  const auto X = std::make_shared<Input>(x_init);
  const auto W = std::make_shared<Input>(w_init);
  const Targets targets{0, 2, 4};

  const auto H = matmul(X, W);
  const auto A = relu(H);
  const auto Loss = cross_entropy_loss(A, targets);

  AutoGrad autograd(Loss);

  // 1. 解析梯度（反向自动微分）
  const dtype loss_val = static_cast<dtype>(autograd.forward());
  autograd.backward();
  const Matrix gx_ad = X->grad();
  const Matrix gw_ad = W->grad();

  // 2. 数值梯度（中心差分）
  const Matrix gx_fd = finite_diff_matrix(autograd, X, 1e-2f);
  const Matrix gw_fd = finite_diff_matrix(autograd, W, 1e-2f);

  // 3. 恢复基准状态并重新反传，保证后续读取 grad() 一致
  X->set_value(x_init);
  W->set_value(w_init);
  autograd.forward();
  autograd.backward();

  const dtype err_x = max_abs_diff(gx_ad, gx_fd);
  const dtype err_w = max_abs_diff(gw_ad, gw_fd);

  std::cout << "Loss: " << loss_val << " | max_err(X): " << err_x << " | max_err(W): " << err_w << std::endl;

  // 组合了 ReLU + CrossEntropy，float 下容差放宽到 1e-2f
  assert(approx_equal(err_x, 0.0f, 1e-2f, 1e-2f));
  assert(approx_equal(err_w, 0.0f, 1e-2f, 1e-2f));
}

// ____________________________________ SGD Train Loop ___________________________________ //

void sgd_step(const std::shared_ptr<Input> &param, const dtype lr) {
  // param <- param - lr * grad
  const Matrix updated = param->value() - lr * param->grad();
  param->set_value(updated);
}

void train_two_layer_mlp_test() {
  const std::size_t N = 6;
  const std::size_t D = 4;
  const std::size_t H = 8;
  const std::size_t C = 3;

  // 构造一个线性可分倾向的小数据集（6 条样本，4 维特征，3 类）
  Matrix x_data(std::vector<dtype>{1.0f,  0.2f, -0.5f, 0.1f,  0.9f, -0.1f, -0.3f, 0.2f, -0.6f, 1.1f,  0.2f, -0.2f,
                                   -0.5f, 0.9f, 0.4f,  -0.1f, 0.1f, -0.4f, 1.2f,  0.3f, -0.1f, -0.6f, 1.0f, 0.2f},
                N, D);
  const Targets targets{0, 0, 1, 1, 2, 2};

  // 确定性初值，方便复现收敛行为
  Matrix w1_init(D, H);
  Matrix b1_init(1, H);
  Matrix w2_init(H, C);
  Matrix b2_init(1, C);

  for (std::size_t i = 0; i < w1_init.data().size(); ++i) {
    w1_init.data()[i] = 0.1f * static_cast<dtype>((i % 7) - 3);
  }
  for (std::size_t i = 0; i < w2_init.data().size(); ++i) {
    w2_init.data()[i] = 0.1f * static_cast<dtype>((i % 5) - 2);
  }

  const auto X = std::make_shared<Input>(x_data);
  Linear fc1(w1_init, b1_init);
  Linear fc2(w2_init, b2_init);

  // 建图：Loss = CE(fc2(ReLU(fc1(X))), targets)
  const auto h1 = relu(fc1.forward(X));
  const auto logits = fc2.forward(h1);
  const auto loss_op = cross_entropy_loss(logits, targets);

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
