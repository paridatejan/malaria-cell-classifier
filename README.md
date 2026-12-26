# Malaria Cell Classifier

**Can a small neural network spot malaria in blood cell images from patients it has never seen?**

A convolutional neural network (CNN) trained on 27,558 microscope images of red blood cells from 200 patients. It has about 80,000 parameters, takes up 1 MB, and trains on two CPU cores, with no GPU.

## Results

Average of three runs, each tested on 30 patients kept out of training:

| Model | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| CNN | **95.8%** | 94.9% | 96.8% | 0.989 |
| CNN, high-sensitivity threshold | 91.2% | 98.2% | 83.8% | 0.989 |
| Logistic regression baseline | 66.3% | - | - | 0.725 |

- **Sensitivity** is the share of infected cells caught. **Specificity** is the share of healthy cells correctly cleared.
- CNN accuracy ranged from 95.0% to 96.4% across the three runs.
- For the first run, the 95% interval for accuracy is 95.0% to 97.8%. It was found by resampling whole patients, because cells from the same person aren't independent.

![ROC curves and confusion matrices](figures/results.png)

## What I looked at

**Testing on new patients.** Each patient contributed many cells, so a random split puts the same people in both training and test. I split by patient instead and compared the two. Here it made little difference: 95.8% by patient and 96.1% at random. That is reassuring, but it had to be checked.

**Choosing the threshold.** Missing an infection is worse than a false alarm. Lowering the threshold, using validation data only, cut missed infections from 5.1% to 1.8%, while false alarms rose from 3.2% to 16.2%. Which is right depends on how the tool would be used.

**Where it fails.** In the first run, one patient out of 30 accounted for a third of all errors. An average accuracy hides that. The most confident false alarms, shown below, have dark stained spots, mostly at the cell's edge. The most confident misses show no obvious parasite at this image size, so some labels may be worth checking.

![Examples of correct and incorrect predictions](figures/examples.png)

## Method

1. **Prepare:** resize every cell to 64 × 64 pixels and read the patient ID from the filename.
2. **Split:** 70% of patients for training, 15% for validation and 15% for testing, with infected and healthy patients split separately.
3. **Train:** four convolution blocks with batch normalisation and dropout. Images are flipped, rotated and brightened at random, because a cell has no right way up.
4. **Evaluate:** three different patient splits, with the threshold chosen on validation data.

## What changed from the coursework

This began as MSc Data Science coursework at Northumbria University in 2025. I later rebuilt it because the original evaluation wasn't reliable:

| Original | Rebuilt |
|---|---|
| No separate test set | Test patients never used in training or tuning |
| Bug: images were shuffled but labels weren't, so the final report didn't match them up | Predictions saved with each cell's name and label |
| One run | Three runs, with intervals |
| 256 × 256 CNN and MobileNetV2 | A smaller 64 × 64 CNN with a simple baseline |

## Limitations

- **This is a learning project, not a medical device.** It hasn't been tested in a clinic.
- It classifies single cells that have already been cut out of the image. It doesn't diagnose a patient.
- All images come from one dataset, so other microscopes, stains or malaria species could give worse results.

## Run it

Check the metrics from the saved predictions, without downloading any images:

```bash
pip install -r requirements.txt
python evaluate.py
```

Train from scratch, using the [NLM malaria cell images](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html):

```bash
python prepare_data.py --images path/to/cell_images
python train.py --split patient --seed 0    # repeat for seeds 0, 1, 2 and --split random
python baseline.py
python evaluate.py
```

Each training run took about 5 to 10 minutes on two CPU cores. The first trained model is saved in `models/malaria_cnn.keras`.

## Data

Rajaraman S. et al. (2018), *Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images*, PeerJ 6:e4568.

## Author

**Tejan Kumar Parida**, MSc Data Science · [LinkedIn](https://www.linkedin.com/in/tejanparida) · [GitHub](https://github.com/paridatejan)
