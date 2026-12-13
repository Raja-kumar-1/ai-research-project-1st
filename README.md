# CNN, LSTM, and Hybrid CNN–LSTM for Sequence Classification

This research-style project compares convolutional neural networks (CNNs),
long short-term memory networks (LSTMs), and a hybrid CNN–LSTM on a controlled
time-series classification task.

## Abstract

The experiment studies whether combining local feature extraction with
sequential modeling helps classify noisy time series. Each generated sequence
contains two short, distinctive motifs. The binary label indicates which motif
appears first. The CNN uses ordered temporal pooling, the LSTM models the
sequence directly, and the hybrid CNN–LSTM passes learned local features to an
LSTM. The experiment trains all three models on the same reproducible data
split and reports held-out accuracy and training time.

## Research question

Does a CNN–LSTM model improve motif-order classification over standalone CNN
and LSTM baselines when local patterns occur at variable positions in a noisy
sequence?

## Method

- **Dataset:** Generated, approximately balanced, one-dimensional sequences
  with Gaussian noise. Labels encode the order of two motifs, and no external
  dataset download is needed.
- **Models:** A 1D CNN with ordered temporal pooling, an LSTM classifier, and a
  1D CNN feature extractor followed by an LSTM.
- **Evaluation:** Held-out classification accuracy and training time. All
  models use the same train/test data, and the random seed is configurable.
- **Scope:** This synthetic benchmark is intended to make the architectures
  easy to run and compare. It is not evidence of performance on real-world
  datasets; a paper submission should additionally evaluate an appropriate
  public dataset and report multiple seeds and statistical variation.

## Run

Requires Python 3.10+ and PyTorch 2.10 or later:

```bash
python -m pip install -r requirements.txt
python train.py
```

The command prints the metrics and writes them to `results.json`. Change the
training setup with options such as:

```bash
python train.py --train-samples 3000 --test-samples 750 --epochs 20 --seed 10
```

Run the focused checks with:

```bash
python -m unittest discover -s tests
```

## References

- Hochreiter, S. and Schmidhuber, J. (1997). “Long Short-Term Memory.”
  *Neural Computation*, 9(8), 1735–1780.
- LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998). “Gradient-Based
  Learning Applied to Document Recognition.” *Proceedings of the IEEE*,
  86(11), 2278–2324.
