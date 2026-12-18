//
// Created by JasonYan on 2026/12/18.
//

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <utility>
#include <vector>

using Value = double;

class Operator;

using Ptr = std::shared_ptr<Operator>;

class Operator {
 protected:
  std::vector<Operator *> inputs;
  Value value_;
  bool has_value_ = false;
  Value grad_;
  bool has_grad_ = false;

 public:
  Operator(std::vector<Operator *> inputs = {}) : inputs(std::move(inputs)) {};
  virtual ~Operator() = default;

  std::vector<Operator *> Inputs() { return inputs; }

  Value Grad() const {
    assert(has_grad_);
    return grad_;
  }

  void Grad(const Value &v) {
    grad_ = v;
    has_grad_ = true;
  }

  virtual Value compute() = 0;
  Value value() {
    if (has_value_)
      return value_;

    value_ = compute();
    has_value_ = true;
    return value_;
  }
  virtual std::vector<Value> gradient(const Value &out_grad) = 0;
};

class Input final : public Operator {
  Value value;

 public:
  explicit Input(const Value &v) : value(v) {}

  Value compute() override { return value; }
  std::vector<Value> gradient(const Value &out_grad) override { return {out_grad}; }
};

class Add final : public Operator {
 public:
  Add(Operator *lhs, Operator *rhs) : Operator({lhs, rhs}) {}

  Value compute() override { return inputs[0]->value() + inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override { return {out_grad, out_grad}; }
};

class Sub final : public Operator {
 public:
  Sub(Operator *lhs, Operator *rhs) : Operator({lhs, rhs}) {}

  Value compute() override { return inputs[0]->value() - inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override { return {out_grad, -out_grad}; }
};

class Mul final : public Operator {
 public:
  Mul(Operator *lhs, Operator *rhs) : Operator({lhs, rhs}) {}

  Value compute() override { return inputs[0]->value() * inputs[1]->value(); }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto x = inputs[0]->value();
    auto y = inputs[1]->value();
    return {y * out_grad, x * out_grad};
  }
};

class Log final : public Operator {
 public:
  explicit Log(Operator *x) : Operator({x}) {}

  Value compute() override { return std::log(inputs[0]->value()); }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto x = inputs[0]->value();
    return {out_grad / x};
  }
};

class Sin final : public Operator {
 public:
  explicit Sin(Operator *x) : Operator({x}) {}

  Value compute() override { return std::sin(inputs[0]->value()); }

  std::vector<Value> gradient(const Value &out_grad) override {
    auto x = inputs[0]->value();
    return {std::cos(x) * out_grad};
  }
};

class AutoGrad {
  Operator *out_;
  std::vector<Operator *> rev_topo_order_;
  std::map<Operator *, Value> out_grads_;

 public:
  AutoGrad(Operator *out) : out_(out) { rev_topo_sort(out); }

  void gradient(const Value &out_grad = 1.0) {
    clear();
    out_grads_[out_] = {out_grad};

    for (auto &node : rev_topo_order_) {
      node->Grad(out_grads_[node]);

      // if (dynamic_cast<Constant *>(node)) {
      //   continue;
      // }

      auto G = node->gradient(node->Grad());
      assert(G.size() == node->Inputs().size() || dynamic_cast<Input *>(node));
      for (int i = 0; i < node->Inputs().size(); ++i) {
        auto input_node = node->Inputs()[i];
        out_grads_[input_node] += G[i];
      }
    }
  }

 private:
  void dfs(Operator *node, std::set<Operator *> &visited) {
    if (!visited.contains(node)) {
      visited.insert(node);
      for (const auto &c : node->Inputs()) {
        dfs(c, visited);
      }
      rev_topo_order_.push_back(node);
    }
  }

  void rev_topo_sort(Operator *out) {
    std::set<Operator *> visited;
    dfs(out, visited);
    std::reverse(rev_topo_order_.begin(), rev_topo_order_.end());
  }

  void clear() {
    for (auto &[_, v] : out_grads_)
      v = 0;
  }
};

int main(int argc, char *argv[]) {
  auto v1 = new Input(2.0);
  auto v2 = new Input(5.0);
  auto v3 = new Log(v1);
  auto v4 = new Mul(v1, v2);
  auto v5 = new Sin(v2);
  auto v6 = new Add(v3, v4);
  auto v7 = new Sub(v6, v5);

  std::cout << v7->compute() << std::endl;  // 11.652

  AutoGrad(v7).gradient();
  std::cout << v1->Grad() << std::endl;  // 5.5
  std::cout << v2->Grad() << std::endl;  // 1.716
}
