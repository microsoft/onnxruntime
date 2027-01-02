#pragma once

#include "Env.h"
#include <atomic>
#include <jsi/jsi.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace facebook::jsi;

namespace onnxruntimejsi {

/**
 * @brief AsyncWorker is a helper class to run a function asynchronously and
 * return a promise.
 *
 * @param rt The runtime to use.
 * @param env The environment to use.
 */
class AsyncWorker : public HostObject, public std::enable_shared_from_this<AsyncWorker> {
 public:
  AsyncWorker(Runtime& rt, std::shared_ptr<Env> env) : rt_(rt), env_(env), cancel_(false) {}

  ~AsyncWorker() override {
    abortAndJoin();
  }

  /**
   * @brief Make sure the value won't be garbage collected during the async
   * operation.
   *
   * @param rt The runtime to use.
   * @param value The value to keep.
   */
  void keepValue(Runtime& rt, const Value& value) {
    keptValues_.push_back(std::make_shared<Value>(rt, value));
  }

  /**
   * @brief Create a promise to be used in the async operation.
   *
   * @param rt The runtime to use.
   * @return The promise.
   */
  Value toPromise(Runtime& rt) {
    auto promiseCtor = rt.global().getPropertyAsFunction(rt, "Promise");

    auto promise = promiseCtor.callAsConstructor(
        rt, Function::createFromHostFunction(
                rt, PropNameID::forAscii(rt, "executor"), 2,
                [this](Runtime& rt, const Value& thisVal, const Value* args,
                       size_t count) -> Value {
                  resolveFunc_ = std::make_shared<Value>(rt, args[0]);
                  rejectFunc_ = std::make_shared<Value>(rt, args[1]);
                  cancel_ = false;
                  worker_ = std::thread([this, weakSelf = weak_from_this()]() {
                    if (!cancel_) {
                      bool finished = false;
                      try {
                        execute();
                        // Dispatch can release the last worker reference on this thread.
                        onFinished();
                        finished = true;
                        // The last JS owner can be released while this thread runs; dispatching through
                        // shared_from_this() would then throw bad_weak_ptr from the catch handler below.
                        if (auto self = weakSelf.lock()) {
                          self->dispatchResolve();
                        }
                      } catch (const std::exception& e) {
                        if (!finished) {
                          onFinished();
                        }
                        if (auto self = weakSelf.lock()) {
                          self->dispatchReject(e.what());
                        }
                      }
                    } else {
                      onFinished();
                    }
                  });
                  return Value::undefined();
                }));
    promise.asObject(rt).setProperty(rt, "__nativeWorker", Object::createFromHostObject(rt, shared_from_this()));
    return promise;
  }

 protected:
  void requestAbort() {
    cancel_ = true;
    onAbort();
  }

  /**
   * @brief Stop and join the worker while the derived object is still alive.
   *
   * A base destructor cannot dispatch virtual calls to a derived onAbort() implementation, so a
   * derived worker with abortable state calls this from its destructor.
   */
  void abortAndJoin() noexcept {
    if (worker_.joinable()) {
      if (worker_.get_id() != std::this_thread::get_id()) {
        // Runs from a destructor, so an escaping exception would terminate the process. Ort calls
        // made by an onAbort() override (e.g. RunOptions::SetTerminate) can throw.
        try {
          requestAbort();
        } catch (...) {
        }
        worker_.join();
      } else {
        worker_.detach();
      }
    }
  }

  virtual void execute() = 0;

  virtual Value onResolve(Runtime& rt) = 0;
  virtual Value onReject(Runtime& rt, const std::string& err) {
    return String::createFromUtf8(rt, err);
  }

  virtual void onAbort() {}

  virtual void onFinished() noexcept {}

 private:
  void dispatchResolve() {
    if (cancel_) return;
    auto self = shared_from_this();
    env_->runOnJsThread([self]() {
      auto resVal = self->onResolve(self->rt_);
      self->resolveFunc_->asObject(self->rt_)
          .asFunction(self->rt_)
          .call(self->rt_, resVal);
      self->clearKeeps();
    });
  }

  void dispatchReject(const std::string& err) {
    if (cancel_) return;
    auto self = shared_from_this();
    env_->runOnJsThread([self, err]() {
      auto resVal = self->onReject(self->rt_, err);
      self->rejectFunc_->asObject(self->rt_)
          .asFunction(self->rt_)
          .call(self->rt_, resVal);
      self->clearKeeps();
    });
  }

  void clearKeeps() {
    keptValues_.clear();
    resolveFunc_.reset();
    rejectFunc_.reset();
  }

  Runtime& rt_;
  std::shared_ptr<Env> env_;
  std::atomic<bool> cancel_;
  std::vector<std::shared_ptr<Value>> keptValues_;
  std::shared_ptr<Value> resolveFunc_;
  std::shared_ptr<Value> rejectFunc_;
  std::thread worker_;
};

}  // namespace onnxruntimejsi
