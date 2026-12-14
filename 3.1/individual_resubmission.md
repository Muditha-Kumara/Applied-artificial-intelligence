# Individual Resubmission: MLP and CNN Experiments

**Student:** Muditha Kumara
**Course:** Applied Artificial Intelligence
**Assignment:** Neural Network Models — MLP and CNN

## 1. Aim

I trained two types of neural network to classify handwritten digits, a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN). I also trained the CNN with two different learning rates. Details of the experiments are in the accompanying Python file. Results are presented here.

## 2. Dataset and preparation

I used the digits dataset from `sklearn.datasets.load_digits`. It has 1797 examples with each example consisting of an 8x8 image with pixel values in the range 0 to 15. The class labels are the digits 0 to 9. I used this dataset since it is small and included with scikit-learn so I didn’t have to go to the effort of downloading it. I split the data into training, validation and test sets in the ratio 70%:15%: 15% using stratified sampling to ensure each set contained examples from each of the 10 digit classes. Thus I had 1257 training examples, 270 validation examples and 270 test examples. Prior to input to the networks each pixel was divided by 16 to give a value in the range 0 to 1. The CNN was given each image with an additional dimension of 1 to give an input of size (1, 8, 8). The MLP had 64 inputs obtained by flattening each image.

## 3. Models and training

| Model | Architecture                                                                                                                                   |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| MLP   | Flattened 64-pixel input → Dense 128 (ReLU) → Dense 64 (ReLU) → Dense 10 output                                                             |
| CNN   | Conv2D 16 filters, 3×3 (ReLU) → 2×2 max-pooling → Conv2D 32 filters, 3×3 (ReLU) → 2×2 max-pooling → Dense 64 (ReLU) → Dense 10 output |

I ran each experiment for 20 epochs with a batch size of 64 using Adam and cross-entropy loss. The first two models had a learning rate of 0.001. For the third model I increased the learning rate to 0.003. Other than that change, I used the same split, seed, etc. to train the models.

The output of the network is 10 values (logits) corresponding to the 10 digits. During training, `CrossEntropyLoss` compares these logits to the true digit to calculate the loss. Gradients are then computed with `loss.backward()` and the model weights updated with `optimizer.step()`. To make predictions, I first apply the softmax function to the logits to get probabilities for each class.

When making predictions on a single image the input to the network should be of shape `(1, 1, 8, 8)`. The output would be logits of shape `(1, 10)` which are then converted to probabilities of shape `(1, 10)`. Using the best CNN model the first test image was correctly predicted to be a 6 with probability 0.9997. Predictions on the first 12 test images are in [cnn_sample_predictions.csv](./cnn_sample_predictions.csv).

## 4. Results

The following results are from the separate 270-image test set. The CNN
configuration was selected using its validation accuracy, not the test results.

| Experiment | Learning rate | Final training accuracy | Final validation accuracy |    Test accuracy |    Test macro F1 |        Test loss |
| ---------- | ------------: | ----------------------: | ------------------------: | ---------------: | ---------------: | ---------------: |
| MLP        |         0.001 |                  98.17% |                    96.67% | **97.04%** | **0.9702** |           0.1048 |
| CNN        |         0.001 |                  97.61% |                    94.44% |           95.93% |           0.9591 |           0.1298 |
| CNN        |         0.003 |                  99.68% |          **97.04%** | **97.04%** |           0.9699 | **0.0908** |

Over the three runs, training loss decreased with each epoch. Validation loss also decreased overall, but with some variation. Of the two learning rates tried with the CNN, 0.003 was better, both in terms of loss and accuracy on the validation set. In that run, the CNN had higher accuracy on the training set than the validation set, indicating some overfitting. The MLP also had good accuracy and a smaller difference between its training and validation accuracy. From the CNN's confusion matrix, it can be seen that, in that run, 3 of the 26 test images of the digit 8 were misclassified.

It was not the case that the CNN was better than the LP on this task. In fact, of the models considered here, the CNN and MLP had the same test set accuracy, to two decimal places, with the MLP having a slightly higher macro F1. More generally, it can't be assumed convolutional layers will be of any benefit when creating a model to classify images.

Detailed training and validation metrics for each epoch are in [experiment_epoch_log.csv](./experiment_epoch_log.csv). Test set metrics are in [experiment_summary.csv](./experiment_summary.csv). Plots of the training and validation curves, along with the confusion matrix for the CNN, follow.

![Training and validation loss and accuracy](./training_curves.png)

![Selected CNN test confusion matrix](./cnn_confusion_matrix.png)

## 5. Challenges and reflection

One issue was finding a compute device to run the training on. PyTorch was able to detect the GPU in the system, but the installed version didn’t support that GPU’s compute capability. So, I ran the training on the CPU, and it completed successfully, with the script recording the device used. Previously, I had expected a CNN would be better suited to learn from images. On this 8 x 8 dataset, an MLP performed very well. Increasing the CNN’s learning rate improved its validation set result, but not enough to consistently outperform the MLP on the test set. More experiments are needed, varying some of these training parameters, on a larger set of images, to determine which model to use on a real image project.

## 6. AI-use disclosure and log

I utilized some of the AI tools on GitHub to assist with various aspects of this project. I would use one of these tools to help with the structure of my written responses, debug code, and explain to me in more detail some of the deep learning concepts I was reading about. I would then include the output generated by the tool, along with any relevant screenshots, in the response I submitted. I did not create any other logs to document the prompts I entered and the responses I received. Therefore, I have no AI-use log to present. This statement is not intended to, in any way, substitute for such a log.

## 8. Files and reproduction

- [**Repository:** ](./individual_mlp_cnn_experiment.py)[Muditha-Kumara/Applied-artificial-intelligence](https://github.com/Muditha-Kumara/Applied-artificial-intelligence)

To reproduce the run, install `numpy`, `scikit-learn`, `torch`, and
`matplotlib`, then run:

```bash
python 3.1/individual_mlp_cnn_experiment.py
```
