//
// Created by JasonYan on 2026/12/18.
//

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

using Value = double;

class Operator;

using OpPtr = std::shared_ptr<Operator>;

class Operator {
  friend class AutoGrad;

 protected:
  std::vector<OpPtr> inputs;
  Value value_ = 0.0;
  bool has_value_ = false;
  Value grad_ = 0.0;
  bool has_grad_ = false;

 public:
  explicit Operator(std::vector<OpPtr> inputs = {}) : inputs(std::move(inputs)) {
    for (const auto &p : inputs)
      assert(p != nullptr);
  }
  virtual ~Operator() = default;

  const std::vector<OpPtr> &Inputs() const { return inputs; }

  [[nodiscard]] Value grad() const {
    assert(has_grad_);
    return grad_;
  }

  void set_grad(const Value &v) {
    grad_ = v;
    has_grad_ = true;
  }

  Value value() {
    if (has_value_)
      return value_;

    value_ = compute();
    has_value_ = true;
    return value_;
  }

 protected:
  virtual Value compute() const = 0;

 private:
  virtual bool is_input() const { return false; }

  void invalidate_value() {
    assert(!is_input());
    value_ = 0.0;
    has_value_ = false;
  }

  void clear_grad() {
    grad_ = 0.0;
    has_grad_ = false;
  }

  virtual std::vector<Value> gradient(const Value &out_grad) = 0;
};

class Input final : public Operator {
 public:
  explicit Input(const Value &v) {
    value_ = v;
    has_value_ = true;
  }

  void set_value(const Value &v) {
    value_ = v;
    has_value_ = true;
    grad_ = 0.0;
    has_grad_ = false;
  }

 private:
  Value compute() const override { throw std::runtime_error("Input always has a value!"); }

  std::vector<Value> gradient(const Value &out_grad) override { throw std::runtime_error("叶子节点不会走反传"); }

  bool is_input() const override { return true; }
};

class Add final : public Operator {
 public:
  Add(const OpPtr &lhs, const OpPtr &rhs) : Operator({lhs, rhs}) {}

 private:
  Value compute() const override { return inputs[0]->value() + inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override { return {out_grad, out_grad}; }
};

class Sub final : public Operator {
 public:
  Sub(const OpPtr &lhs, const OpPtr &rhs) : Operator({lhs, rhs}) {}

 private:
  Value compute() const override { return inputs[0]->value() - inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override { return {out_grad, -out_grad}; }
};

class Mul final : public Operator {
 public:
  Mul(const OpPtr &lhs, const OpPtr &rhs) : Operator({lhs, rhs}) {}

 private:
  Value compute() const override { return inputs[0]->value() * inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto x = inputs[0]->value();
    auto y = inputs[1]->value();
    return {y * out_grad, x * out_grad};
  }
};

class Log final : public Operator {
 public:
  explicit Log(const OpPtr &x) : Operator({x}) {}

 private:
  Value compute() const override {
    auto v = inputs[0]->value();
    assert(v > 0);
    return std::log(v);
  }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto v = inputs[0]->value();
    assert(v > 0);
    return {out_grad / v};
  }
};

class Sin final : public Operator {
 public:
  explicit Sin(const OpPtr &x) : Operator({x}) {}

 private:
  Value compute() const override { return std::sin(inputs[0]->value()); }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto x = inputs[0]->value();
    return {std::cos(x) * out_grad};
  }
};

template <typename T>
OpPtr MakeOperator(const OpPtr &x, const OpPtr &y) {
  return std::make_shared<T>(x, y);
}

template <typename T>
OpPtr MakeOperator(const OpPtr &x) {
  return std::make_shared<T>(x);
}

class AutoGrad {
  OpPtr out_;
  std::vector<OpPtr> rev_topo_order_;
  std::map<OpPtr, Value> out_grads_;

 public:
  explicit AutoGrad(const OpPtr &out) : out_(out) {
    assert(out_ != nullptr);
    rev_topo_sort(out);
  }

  Value forward() {
    invalidate_value();
    return out_->value();
  }

  void backward(const Value &out_grad = 1.0) {
    clear_grad();
    out_grads_[out_] = out_grad;

    for (auto &node : rev_topo_order_) {
      node->set_grad(out_grads_[node]);
      if (node->is_input())
        continue;

      auto G = node->gradient(node->grad());
      assert(G.size() == node->Inputs().size());
      for (size_t i = 0; i < node->Inputs().size(); ++i) {
        auto input_node = node->Inputs()[i];
        out_grads_[input_node] += G[i];
      }
    }
  }

 private:
  void dfs(const OpPtr &node, std::set<OpPtr> &visited) {
    if (!visited.contains(node)) {
      visited.insert(node);
      for (const auto &c : node->Inputs()) {
        dfs(c, visited);
      }
      rev_topo_order_.push_back(node);
    }
  }

  void rev_topo_sort(const OpPtr &out) {
    std::set<OpPtr> visited;
    dfs(out, visited);
    std::reverse(rev_topo_order_.begin(), rev_topo_order_.end());
  }

  void invalidate_value() {
    for (auto &node : rev_topo_order_)
      if (!node->is_input())
        node->invalidate_value();
  }

  void clear_grad() {
    for (auto &node : rev_topo_order_) {
      node->clear_grad();
      out_grads_[node] = 0.0;
    }
  }
};

// _________________________________________________ Test _________________________________________________

double finite_diff_grad(AutoGrad &autograd, const std::shared_ptr<Input> &target,
                        const std::vector<std::pair<std::shared_ptr<Input>, Value>> &inputs, Value eps = 1e-6) {
  const Value orig = target->value();

  target->set_value(orig + eps);
  const Value f_plus = autograd.forward();

  target->set_value(orig - eps);
  const Value f_minus = autograd.forward();

  // 恢复原始输入，避免污染后续前向/反传状态
  target->set_value(orig);
  autograd.forward();

  // 保持外部传入的 inputs 基准一致（防止多输入时残留修改）
  for (const auto &[inp, v] : inputs) {
    if (inp != target && inp->value() != v) {
      inp->set_value(v);
    }
  }
  autograd.forward();

  return (f_plus - f_minus) / (2.0 * eps);
}

void check_gradients(const std::shared_ptr<Input> &v1, const std::shared_ptr<Input> &v2, AutoGrad &autograd, Value x1,
                     Value x2, Value tol = 1e-7) {
  v1->set_value(x1);
  v2->set_value(x2);

  const Value y = autograd.forward();
  autograd.backward();

  const Value g1_ad = v1->grad();
  const Value g2_ad = v2->grad();

  const std::vector<std::pair<std::shared_ptr<Input>, Value>> snapshot = {{v1, x1}, {v2, x2}};
  const Value g1_fd = finite_diff_grad(autograd, v1, snapshot);
  const Value g2_fd = finite_diff_grad(autograd, v2, snapshot);

  // finite_diff_grad 会改动节点状态，最后再跑一次 backward 恢复 v1/v2 的 grad()
  v1->set_value(x1);
  v2->set_value(x2);
  autograd.forward();
  autograd.backward();

  const Value err1 = std::abs(g1_ad - g1_fd);
  const Value err2 = std::abs(g2_ad - g2_fd);

  std::cout << "[(" << x1 << ", " << x2 << ")] y=" << y << " | ad=(" << g1_ad << ", " << g2_ad << ")"
            << " | fd=(" << g1_fd << ", " << g2_fd << ")"
            << " | err=(" << err1 << ", " << err2 << ")\n";

  assert(err1 < tol);
  assert(err2 < tol);
}

void test() {
  const auto v1 = std::make_shared<Input>(2.0);
  const auto v2 = std::make_shared<Input>(5.0);
  const auto v3 = MakeOperator<Log>(v1);
  const auto v4 = MakeOperator<Mul>(v1, v2);
  const auto v5 = MakeOperator<Sin>(v2);
  const auto v6 = MakeOperator<Add>(v3, v4);
  const auto v7 = MakeOperator<Sub>(v6, v5);

  AutoGrad autograd(v7);

  check_gradients(v1, v2, autograd, 2.0, 5.0);
  check_gradients(v1, v2, autograd, 2.1, 5.1);
}

// _______________________________________________ Test End _______________________________________________

int main(int argc, char *argv[]) {
  const auto v1 = std::make_shared<Input>(2.0);
  const auto v2 = std::make_shared<Input>(5.0);
  const auto v3 = MakeOperator<Log>(v1);
  const auto v4 = MakeOperator<Mul>(v1, v2);
  const auto v5 = MakeOperator<Sin>(v2);
  const auto v6 = MakeOperator<Add>(v3, v4);
  const auto v7 = MakeOperator<Sub>(v6, v5);

  AutoGrad autograd(v7);
  std::cout << autograd.forward() << std::endl;  // 11.652
  std::cout << v7->value() << std::endl;
  autograd.backward();
  std::cout << v1->grad() << " " << v2->grad() << std::endl;  // 5.5  1.716

  v1->set_value(2.1);
  v2->set_value(5.1);

  std::cout << autograd.forward() << std::endl;  // 重新计算，不再是旧值
  autograd.backward();                           // 梯度也按新输入重算
  std::cout << v1->grad() << " " << v2->grad() << std::endl;

  test();
}
