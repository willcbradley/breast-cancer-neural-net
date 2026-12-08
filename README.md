Neural net, built from scratch to classify benign vs malignant breast lesions from the Wisconsin Diagnostic Dataset. Best config during hyperparameter tuning showed 98.46% validation accuracy and 100% accuracy on 114 unseen test datapoints.

I highly doubt this is sota, but maybe you'll find it interesting.


## Requirements

 - python 3.13.5
 - numpy 2.2.4
 - pandas 2.2.3
 - matplotlib 3.10.1 (optional: for visualising data)

## Setup

1. Clone and enter the repo:

```
git clone https://github.com/willcbradley/wdbc-neural-net.git
cd wdbc-neural-net
```

2. (Optional) set up and enter a virtual environment:

```
python -m venv .venv
source .venv/bin/activate
```

3. Install requirements (there are few!):

```
pip install -r requirements.txt
```

## Training

1. Play around with the hyperparam tuning values (or set fixed ones) within `main.py`. If you don't want to run a sweep, you'll need to swap out the tune() function call for cross_validate() and hardcode your chosen values into the function calls.

2. Once you've done that (or if you want to leave defaults), run the code:

```
cd src
python main.py
```

During training, you'll see validation fold accuracies + means for each run, followed by an overall accuracy on test data.

_(I have no previous experience making neural nets, and this is only a first attempt. By all means poke around in the code and make improvements!)_

## Please Note:

This is for purely educational purposes. I spun this model up over the course of a week - it is not clinically validated, and never will be. Do not, under any circumstances, use this model to inform patient care.
