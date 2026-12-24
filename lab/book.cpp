#include <algorithm>
#include <list>
#include <map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <unordered_map>
namespace py = pybind11;
struct Order {
  long long id;
  int qty;
  size_t slot;
};
using Queue = std::list<Order>;
// A dynamic Fenwick index stores remaining lots by FIFO slot. List
// iterators stay valid when sparse indices are compacted.
struct Level {
  Queue fifo;
  std::vector<long long> tree{0};
  long long total = 0;

  long long prefix(size_t i) const {
    long long sum = 0;
    for (; i; i -= i & -i)
      sum += tree[i];
    return sum;
  }
  void append(Order &o) {
    size_t i = tree.size();
    o.slot = i;
    tree.push_back(total - prefix(i - (i & -i)) + o.qty);
    total += o.qty;
  }
  void remove(Queue::iterator it, int size) {
    total -= size;
    for (size_t i = it->slot; i < tree.size(); i += i & -i)
      tree[i] -= size;
    it->qty -= size;
    if (!it->qty)
      fifo.erase(it);
    if (tree.size() > 2 * fifo.size() + 64) {
      tree.assign(1, 0);
      total = 0;
      for (auto &order : fifo)
        append(order);
    }
  }
};
using Levels = std::map<int, Level>;
struct Location {
  bool buy;
  int key;
  Queue::iterator pos;
};
using Trades = std::vector<std::tuple<long long, long long, int, int>>;
class Book {
  // Negative bid keys put both best prices at begin().
  Levels bids, asks;
  std::unordered_map<long long, Location> active;

public:
  bool cancel(long long id) {
    auto found = active.find(id);
    if (found == active.end())
      return false;
    auto [buy, key, pos] = found->second;
    auto &levels = buy ? bids : asks;
    auto level = levels.find(key);
    level->second.remove(pos, pos->qty);
    if (level->second.fifo.empty())
      levels.erase(level);
    active.erase(found);
    return true;
  }
  long long ahead(long long id) const {
    auto [buy, key, pos] = active.at(id);
    const auto &q = (buy ? bids : asks).at(key);
    return q.prefix(pos->slot - 1);
  }
  std::vector<std::pair<int, long long>> depth(bool buy, int n) const {
    std::vector<std::pair<int, long long>> result;
    for (auto &[key, q] : buy ? bids : asks) {
      if (n <= 0)
        break;
      --n;
      result.emplace_back(std::abs(key), q.total);
    }
    return result;
  }
  Trades submit(long long id, bool buy, int price, int qty,
                const std::string &kind) {
    if (active.count(id) || qty <= 0 || (kind != "market" && price <= 0) ||
        (kind != "limit" && kind != "market" && kind != "ioc" && kind != "fok"))
      throw std::invalid_argument("invalid order or duplicate live ID");
    auto &other = buy ? asks : bids;
    auto crosses = [&](int key) {
      return kind == "market" || key <= (buy ? price : -price);
    };
    if (kind == "fok") {
      long long need = qty;
      for (auto &[key, q] : other) {
        if (!crosses(key))
          break;
        need -= q.total;
        if (need <= 0)
          break;
      }
      if (need > 0)
        return {};
    }
    Trades trades;
    while (qty && !other.empty() && crosses(other.begin()->first)) {
      auto &[key, q] = *other.begin();
      auto &maker = q.fifo.front();
      int fill = std::min(qty, maker.qty);
      trades.emplace_back(maker.id, id, std::abs(key), fill);
      qty -= fill;
      if (maker.qty == fill)
        active.erase(maker.id);
      q.remove(q.fifo.begin(), fill);
      if (q.fifo.empty())
        other.erase(other.begin());
    }
    if (qty && kind == "limit") {
      int key = buy ? -price : price;
      auto &q = (buy ? bids : asks)[key];
      q.fifo.push_back({id, qty, 0});
      q.append(q.fifo.back());
      active.emplace(id, Location{buy, key, std::prev(q.fifo.end())});
    }
    return trades;
  }
};
PYBIND11_MODULE(native, m) {
  py::class_<Book>(m, "Book")
      .def(py::init<>())
      .def("submit", &Book::submit)
      .def("cancel", &Book::cancel)
      .def("ahead", &Book::ahead)
      .def("depth", &Book::depth);
}
