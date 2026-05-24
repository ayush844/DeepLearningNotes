# Practical Deep Learning for Coders — Lesson 1 Notes
> Based on Jeremy Howard's fast.ai course (v5), the "Is it a Bird?" notebook, and Chapter 1 of the fastai book.

---

## Table of Contents
1. [The Big Picture: What Changed?](#1-the-big-picture-what-changed)
2. [Deep Learning Is for Everyone](#2-deep-learning-is-for-everyone)
3. [What Is Machine Learning?](#3-what-is-machine-learning)
4. [What Is a Neural Network?](#4-what-is-a-neural-network)
5. [How Neural Networks Learn Features](#5-how-neural-networks-learn-features)
6. [The Tools: PyTorch, fastai, and Jupyter](#6-the-tools-pytorch-fastai-and-jupyter)
7. [Project: "Is it a Bird?" — Full Walkthrough](#7-project-is-it-a-bird--full-walkthrough)
8. [The DataBlock API — Deep Dive](#8-the-datablock-api--deep-dive)
9. [Learner, Pretrained Models & Fine-Tuning](#9-learner-pretrained-models--fine-tuning)
10. [Other Applications of the Same Pattern](#10-other-applications-of-the-same-pattern)
11. [Limitations of Machine Learning](#11-limitations-of-machine-learning)
12. [How the Course Is Taught](#12-how-the-course-is-taught)
13. [Key Jargon Glossary](#13-key-jargon-glossary)

---

## 1. The Big Picture: What Changed?

In 2015, an xkcd comic joked that checking whether something is a bird in a photo is "nearly impossible." Today, you can build exactly that system in **about 2 minutes, for free, on a laptop**.

This wasn't magic. Several things changed simultaneously:
- Massive publicly available pretrained models (e.g. ResNet trained on ImageNet)
- Free cloud GPU servers (Kaggle, Colab, etc.)
- High-level libraries like fastai that wrap complex code in simple APIs
- The concept of **transfer learning** — reusing a model trained on one task for another

The key insight is: **you don't need lots of math, lots of data, or expensive computers** to do world-class deep learning for most real-world problems.

| Myth | Truth |
|---|---|
| Needs lots of math | High school math is enough to start |
| Needs lots of data | State-of-the-art results with <50 items possible |
| Needs expensive GPUs | Free cloud servers work fine |

---

## 2. Deep Learning Is for Everyone

Deep learning is a technique to extract and transform data using **multiple layers of neural networks**. Each layer refines inputs from the previous layer. The network learns to perform tasks by minimizing its errors automatically.

### Where deep learning excels today:
- **NLP**: Question answering, speech recognition, summarization, translation
- **Computer Vision**: Image classification, object detection, face recognition, satellite imagery
- **Medicine**: Radiology (CT, MRI, X-ray), pathology slides, diabetic retinopathy
- **Biology**: Protein folding, genomics, cell classification
- **Recommendation systems**: Spotify, Netflix, Google Search
- **Games**: Chess, Go, Atari, real-time strategy
- **Robotics**: Picking up shiny/transparent objects
- And much more...

**Rule of thumb:** If a human can do the task reasonably quickly (even if it takes an expert), deep learning will likely be good at it. If it requires long chains of logical reasoning over extended periods with little data, maybe not.

---

## 3. What Is Machine Learning?

Traditional programming: you write **explicit steps** → computer follows them.

Machine learning (as described by Arthur Samuel, 1949): instead of telling the computer the exact steps, **show it examples and let it figure out how to solve the problem itself**.

### The Training Loop (Samuel's Framework)

```
Inputs ──┐
         ├──► Model ──► Results ──► Loss (how wrong?)
Weights ─┘                              │
    ▲                                   │
    └─────────── Update weights ◄───────┘
```

1. **Inputs** — the raw data (e.g., image pixels)
2. **Weights / Parameters** — numbers the model uses internally; start random
3. **Model** — a mathematical function (neural network) applied to inputs × weights
4. **Results / Predictions** — what the model outputs (e.g., "bird" or "not bird")
5. **Loss** — a number that says how wrong the predictions are
6. **Update** — use the loss to slightly improve the weights (via SGD)

Repeat this loop many times → model gets progressively better.

### Modern Terminology Map

| Samuel's Term | Modern Term |
|---|---|
| Weight assignment | Parameters |
| Model performance | Loss |
| Automatic performance testing | Metrics (e.g., accuracy, error rate) |
| Mechanism to improve | Stochastic Gradient Descent (SGD) |
| Program | Architecture |

Once training is done, the weights are **fixed into the model**. A trained model is just like a regular program: inputs → outputs.

---

## 4. What Is a Neural Network?

A neural network is a specific type of machine learning model. Here's what it actually does, step by step:

1. Take inputs (e.g., pixel values of an image)
2. Multiply them by a set of weights, then add them up → produces a new set of numbers
3. Take all negative numbers and replace them with zeros (this is the **ReLU activation**)
4. Repeat steps 2–3 for several "layers"
5. The final layer produces predictions

This sounds trivially simple, but it turns out that repeating "multiply, add, zero out negatives" many times creates an **infinitely flexible function** — this is proven by the **Universal Approximation Theorem**. In theory, a neural network with enough layers can approximate any computable function.

So the key advantages of neural networks:
- No need to hand-code features
- Flexible enough to learn almost any mapping from input to output
- Can be updated automatically using SGD

---

## 5. How Neural Networks Learn Features

Before neural networks, building a vision system required **hand-crafting features**. For example, a 2012 Stanford project predicting breast cancer survival from pathology slides required:
- A large team of mathematicians, computer scientists, and pathologists
- Thousands of hand-crafted features (e.g., "relationships between epithelial nuclear neighbors")
- Years of work

Neural networks **learn features automatically**. Researchers (Zeiler & Fergus, 2013) visualized what a trained neural network had actually learned in its weights:

- **Layer 1**: Simple things — diagonal edges, color gradients (red↔green, yellow↔blue)
- **Layer 2**: More complex — corners, curves, circles
- **Layer 3 and beyond**: Even more complex — repeating geometric patterns, flower petal edges, text-like shapes

The deeper the layer, the more sophisticated the feature it detects. This is why the field is called "**deep** learning" — it uses deep (many-layered) networks.

The critical insight: **you don't tell the network what features to look for. It figures them out from data.**

---

## 6. The Tools: PyTorch, fastai, and Jupyter

### PyTorch
- The most popular deep learning framework in research (Tensorflow was dominant before ~2018, now declining)
- Flexible, fast, used in most top research papers
- Low-level: good for building on top of, but requires verbose code for simple things

### fastai
- A high-level library built **on top of PyTorch**
- Same underlying power, much less code
- Encodes best practices so you get good results by default
- Won the 2020 best paper award in Information journal

Example: implementing AdamW optimizer
```python
# Plain PyTorch — many dozens of lines
# fastai — ~3 lines
learn.fine_tune(3)
```

### Jupyter Notebooks
- Interactive web-based environment combining code, prose, and output (text, images, graphs)
- The de facto standard tool for data science and deep learning experimentation
- Won the 2017 ACM Software System Award
- Cells can be code (Python) or markdown (formatted text)
- `Shift+Enter` to run a cell
- Lines starting with `!` run shell/bash commands, not Python
- Widely used on cloud platforms: Kaggle, Google Colab

---

## 7. Project: "Is it a Bird?" — Full Walkthrough

This is the complete project from the notebook. We will classify images into "bird" or "forest" (a proxy for "not bird").

### Step 0: Setup
```python
# On Kaggle, always upgrade to latest fastai
!pip install -Uqq fastai 'duckduckgo_search>=6.2'
!pip install -U ddgs
```

### Step 1: Search and Download Images

```python
from ddgs import DDGS
from fastcore.all import *

# Helper function: returns a list of image URLs from DuckDuckGo
def search_images(keywords, max_images=200):
    return L(DDGS().images(keywords, max_results=max_images)).itemgot('image')
```

**What `L` is:** fastai's version of a Python list with extra convenience methods. `.itemgot('image')` extracts the `'image'` key from each result dictionary.

```python
# Test: search for one bird photo and download it
from fastdownload import download_url

urls = search_images('bird photos', max_images=1)
dest = 'bird.jpg'
download_url(urls[0], dest, show_progress=False)

# View the image
from fastai.vision.all import *
im = Image.open(dest)
im.to_thumb(256, 256)  # Show a 256x256 thumbnail
```

**Best practice:** Always visually inspect your data at every step to make sure it looks reasonable before proceeding.

```python
# Download 200 images each of "bird" and "forest"
import time
searches = 'forest', 'bird'
path = Path('bird_or_not')  # Path object — much easier than os.path

for o in searches:
    dest = (path/o)
    dest.mkdir(exist_ok=True, parents=True)
    download_images(dest, urls=search_images(f'{o} photo'))
    time.sleep(5)  # Be polite to DuckDuckGo's servers
    resize_images(path/o, max_size=400, dest=path/o)
```

**Why resize?** GPUs process images very quickly, but the bottleneck is often just opening and loading image files from disk. Smaller images (≤400px) mean much faster training with almost no quality loss.

**Why `time.sleep(5)`?** Rate-limiting — avoids hammering DuckDuckGo and getting blocked.

### Step 2: Clean the Data

Some downloaded images may be broken (truncated, wrong format, etc.). Training on broken images will crash your model.

```python
# Find broken images
failed = verify_images(get_image_files(path))

# Delete the broken ones
failed.map(Path.unlink)

print(len(failed))  # How many were removed
```

`get_image_files(path)` recursively finds all image files under `path`. `verify_images()` tries to open each one and flags any that fail.

### Step 3: Create a DataBlock

The `DataBlock` is the central abstraction in fastai for telling the library about your data. It answers five questions:

```python
from fastai.vision.all import *

dls = DataBlock(
    blocks=(ImageBlock, CategoryBlock),       # 1. What are inputs & outputs?
    get_items=get_image_files,                # 2. Where is the data?
    splitter=RandomSplitter(valid_pct=0.2, seed=42),  # 3. How to split train/valid?
    get_y=parent_label,                       # 4. How to get the label?
    item_tfms=[Resize(192, method='squish')]  # 5. Any per-item transforms?
).dataloaders(path, bs=32)
```

#### Breaking down each parameter:

**`blocks=(ImageBlock, CategoryBlock)`**
- Tells fastai: inputs are images, outputs are categories (one of a fixed set of labels)
- fastai uses this to know what kind of model to build

**`get_items=get_image_files`**
- A function that, given a path, returns a list of all items (here: all image files)
- Called every time the DataBlock needs to find what data exists

**`splitter=RandomSplitter(valid_pct=0.2, seed=42)`**
- Splits data into training set (80%) and validation set (20%), randomly
- `seed=42` ensures the same split every run (reproducibility)
- The **validation set** is critical: it's data the model never trains on, used only to measure how well it generalizes

**`get_y=parent_label`**
- `parent_label` is a fastai function that returns the name of the parent folder of a file
- Since we saved images to `bird_or_not/bird/` and `bird_or_not/forest/`, the folder name IS the label
- This is a very common convention: label = folder name

**`item_tfms=[Resize(192, method='squish')]`**
- Before training, resize every image to exactly 192×192 pixels
- `method='squish'` squishes (distorts aspect ratio) rather than cropping
- Needed because neural networks require all inputs to be the same size

**`.dataloaders(path, bs=32)`**
- Converts the DataBlock into `DataLoaders` — the actual PyTorch object that feeds batches to the model
- `bs=32` means batch size of 32 (32 images processed at once)

```python
# Always visually verify your data
dls.show_batch(max_n=6)
```

`show_batch()` shows a sample of images with their labels. This is only possible in computer vision — a huge advantage over other data types.

### Step 4: Train the Model

```python
learn = vision_learner(dls, resnet18, metrics=error_rate)
learn.fine_tune(3)
```

**`vision_learner(dls, resnet18, metrics=error_rate)`**
- Creates a `Learner` — the fastai object combining model + data
- `resnet18` is the model architecture (ResNet with 18 layers), one of the fastest and most widely used
- `metrics=error_rate` — what to display during training (not used for training, just for us to read)
- Automatically downloads pretrained ResNet18 weights from the internet

**`learn.fine_tune(3)`**
- Trains for 3 epochs using fastai's fine-tuning best practices
- Automatically uses transfer learning correctly (see next section)

Training output looks like:
```
epoch  train_loss  valid_loss  error_rate  time
0      0.312       0.143       0.05        00:12
1      0.178       0.089       0.02        00:14
2      0.135       0.071       0.01        00:14
```

### Step 5: Make Predictions

```python
is_bird, _, probs = learn.predict(PILImage.create('bird.jpg'))
print(f"This is a: {is_bird}.")
print(f"Probability it's a bird: {probs[0]:.4f}")
```

`learn.predict()` returns a tuple of three things:
1. **The predicted label** as a string (e.g., `"bird"`)
2. **The predicted label** as an integer index
3. **Probabilities** for each class as a tensor (e.g., `[0.9998, 0.0002]` for bird, forest)

Result: `Probability it's a bird: 1.0000`

Once trained, a model is just a function you can call anywhere in your code.

---

## 8. The DataBlock API — Deep Dive

The DataBlock answers the question: **"How do I get my data into my model?"**

This is where most of your time is actually spent in practice — not tweaking architectures. fastai has found that there are a small number of types of models that work for nearly all applications, but the data pipeline is almost always custom.

### Key concepts:

**Training set vs. Validation set**
- **Training set**: data the model learns from
- **Validation set**: data held out, never shown during training, used to measure real accuracy
- fastai **requires** a validation set — it won't let you train without one
- Without a validation set, you have no idea if your model is overfitting (memorizing training data instead of learning)

**DataLoaders (`dls`)**
- The output of `.dataloaders()` on a DataBlock
- Contains iterators that PyTorch loops through during training
- Feeds data in batches (groups of images) — necessary for GPU parallelism
- A GPU can do thousands of operations simultaneously, so it needs thousands of inputs at once

**show_batch()**
- `dls.show_batch()` displays a batch of your data with labels
- Always call this to verify your data looks right before training

---

## 9. Learner, Pretrained Models & Fine-Tuning

### The Learner

```python
learn = vision_learner(dls, resnet18, metrics=error_rate)
```

A `Learner` combines:
- A **model** (the neural network architecture)
- The **data** (via DataLoaders)
- A **loss function** (automatically chosen based on your task)
- **Metrics** (for display only, not used in training)

### Pretrained Models

When you call `vision_learner`, the first thing it does is download `resnet18.pth` — a file containing weights already trained on **ImageNet** (1.3 million images, 1000 categories).

This is why we can train so fast with so little data: the model already "knows" how to see — it can detect edges, shapes, textures, and objects. We just need to teach it the specific difference between our categories.

**The timm library**: fastai integrates `timm` (PyTorch Image Models), the largest collection of computer vision models. You can use any of them:
```python
learn = vision_learner(dls, 'convnext_small', metrics=error_rate)  # Using a timm model
```
The `resnet` family is a great default for most tasks.

### Fine-Tuning

```python
learn.fine_tune(3)  # 3 epochs
```

Fine-tuning = taking pretrained weights and **carefully adjusting them** to work on your specific dataset.

fastai's `fine_tune()` does this automatically using best practices:
1. First trains just the final layer(s) (so the pretrained features aren't destroyed immediately)
2. Then gradually unfreezes and trains the whole network at appropriate learning rates

Without fine-tuning, you'd have to train from scratch with random weights — requiring much more data and time.

---

## 10. Other Applications of the Same Pattern

The same pattern (DataBlock → Learner → fine_tune) works for many different tasks.

### Image Segmentation
Classify every individual pixel in an image (e.g., "this pixel is road, this is sky, this is car").

```python
# Create segmentation DataLoaders
dls = SegmentationDataLoaders.from_label_func(
    path, bs=8, fnames=fns,
    label_func=lambda o: path/'labels'/f'{o.stem}_P{o.suffix}',
    codes=np.loadtxt(path/'codes.txt', dtype=str)
)

# Create and train a UNet segmentation learner
learn = unet_learner(dls, resnet34)
learn.fine_tune(8)
```

### Tabular Analysis (Spreadsheets)
Predicting a column in a table from other columns.

```python
dls = TabularDataLoaders.from_csv(
    path/'adult.csv', path=path, y_names='salary',
    y_block=CategoryBlock(),
    cat_names=['workclass', 'education', ...],
    cont_names=['age', 'fnlwgt', ...],
    procs=[Categorify, FillMissing, Normalize]
)
learn = tabular_learner(dls, layers=[200, 100], metrics=accuracy)
learn.fit_one_cycle(3)  # Note: fit, not fine_tune — no pretrained model for tables
```

Note: use `fit_one_cycle()` instead of `fine_tune()` for tabular data, because there's no "universal" pretrained model for arbitrary tables the way there is for images.

### Collaborative Filtering (Recommendation Systems)
Predict which products a user will like, based on the ratings of similar users.

```python
dls = CollabDataLoaders.from_csv(path/'ratings.csv')
learn = collab_learner(dls, y_range=(0.5, 5.5))
learn.fine_tune(10)
learn.show_results()
```

### Using Image Classifiers for Non-Image Problems (Creative Application)
The image classifier pipeline can be applied to non-image data by converting data to images first:
- **Audio**: Convert sound waves to spectrograms (pictures of frequency over time) → image classifier
- **Time series**: Plot the time series as an image → image classifier
- **Fraud detection**: Convert mouse movement patterns (clicks as dots, movements as lines, speed as color) to images → image classifier

This creativity led a fast.ai student (working at Splunk) to a new patented product!

---

## 11. Limitations of Machine Learning

Understanding these is crucial for responsible use:

**1. A model can only learn from data it has seen.**
It cannot extrapolate beyond its training distribution.

**2. A model needs labeled data.**
Images alone aren't enough — you need to tell the model what each image is.

**3. Models make predictions, not recommended actions.**
A recommendation model predicts what you're likely to buy, not what would make you happiest.

**4. Feedback loops can amplify biases.**
Example: a predictive policing model trained on historical arrest data → used to decide where to police → more arrests in those areas → data fed back → model becomes more biased. This is a dangerous positive feedback loop.

**5. The training/validation split matters enormously.**
If your validation set accidentally overlaps with training data, your accuracy metrics are meaningless.

---

## 12. How the Course Is Taught

The course uses a **top-down** approach, inspired by educational research:

- Start by **doing** (train a working model in lesson 1)
- Then gradually understand **why** it works
- Just like learning sports: play the game first, learn the rules gradually

This is the opposite of traditional academic courses that start with linear algebra and calculus. The goal: **be very good at building and deploying models first**, then understand theory as needed.

The same top-down philosophy applies to the homework:
1. Run the Kaggle notebooks yourself
2. Try the bird/forest exercise with your own categories (3-4 classes is great)
3. Read Chapter 1 of the fastai book (same concepts, different presentation — learning is better when you encounter ideas from multiple angles)
4. Share your project on the forums

---

## 13. Key Jargon Glossary

| Term | Meaning |
|---|---|
| **Architecture** | The mathematical structure/design of a neural network (e.g., ResNet18) |
| **Parameters / Weights** | The numbers inside a model that get adjusted during training |
| **Training set** | Data the model learns from |
| **Validation set** | Held-out data to measure real accuracy; never seen during training |
| **Epoch** | One full pass through the entire training dataset |
| **Batch / Mini-batch** | A small group of samples processed together in one training step |
| **Loss** | A number measuring how wrong the model's predictions are; lower = better |
| **Metric** | A human-readable measure of model quality (e.g., accuracy, error rate) |
| **SGD** | Stochastic Gradient Descent — the algorithm that updates weights to reduce loss |
| **Transfer learning** | Starting with a model trained on one task and adapting it to another |
| **Fine-tuning** | Carefully adjusting a pretrained model's weights for a new task |
| **Pretrained model** | A model already trained on a large dataset (e.g., ImageNet) |
| **DataBlock** | fastai's API for describing how to load, label, and split your data |
| **DataLoaders** | PyTorch objects that feed batches of data to the model during training |
| **Learner** | fastai's object combining model + data + loss function |
| **ResNet** | A family of neural network architectures (ResNet18, ResNet34, etc.) — great defaults |
| **ImageNet** | A dataset of 1.3M images across 1000 categories; standard benchmark |
| **ReLU** | "Rectified Linear Unit" — replaces negative values with 0; key nonlinearity in neural nets |
| **Universal Approximation Theorem** | Proves that neural networks can approximate any function given enough capacity |
| **GPU** | Graphics Processing Unit — runs thousands of operations in parallel; essential for deep learning |

---

## Quick Reference: The 5-Line Model

This is essentially all you need to train a working image classifier:

```python
from fastai.vision.all import *

# 1. Define data
dls = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    get_y=parent_label,
    item_tfms=Resize(192, method='squish')
).dataloaders(path, bs=32)

# 2. Create learner
learn = vision_learner(dls, resnet18, metrics=error_rate)

# 3. Train
learn.fine_tune(3)

# 4. Predict
label, _, probs = learn.predict(PILImage.create('myimage.jpg'))
```

That's deep learning in 2024. What was a joke in 2015 is now four lines of code.