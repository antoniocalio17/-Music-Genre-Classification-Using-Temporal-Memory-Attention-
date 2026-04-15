# Temporal Memory Attention for Music Genre Classification
## Mini-Project for Advanced Machine Learning
#### *Antonio Caliò* **antc@itu.dk** | *Edoardo Lucini* **edlu@itu.dk**

## Introduction
With the primary objective of creating playlists that suggest songs, interest in music genre categorization (MGC) has grown thanks to high-tech multimedia tools.
Here we propose a music genre classification architecture inspired by Wang et al. 2021, using their Temporal Memory Attention block to capture long-range temporal relations between features within a song.
Our goal is twofold: we first want to test whether the Temporal Memory Attention block gives competitive accuracy metrics with respect to other SOTA solutions. Secondly, we want to answer the question of which feature are the best to represent a song for this task. 

## Background 
Convolutional neural networks have become a mainstay of music genre classification. A typical approach is to convert audio to a 2D time–frequency image (e.g. a Mel-spectrogram) and apply 2D-CNNs, treating genre classification analogously to image recognition. Early CNN architectures for MGC (e.g. Piczak’s two-layer CNN on log-mel spectra) already surpassed many traditional classifiers. More recent CNN models (often adapted from successful vision architectures) extract hierarchical features from spectrograms to discriminate genres. For example, Ahmed et al. compared several deep models on the GTZAN genre dataset and observed that a carefully-tuned CNN significantly outperformed other models (including fully-connected networks, SVMs, and LSTMs) when trained on spectrogram inputs. State-of-the-art CNNs often use deep architectures (e.g. ResNet or VGG variants) and may incorporate techniques like residual connections or multi-scale filters. For instance, Chen et al. (2023) propose a parallel ensemble of three CNNs (processing different signal transforms) and achieved 96.1% accuracy on the GTZAN benchmark. This underscores that pure CNN-based approaches continue to be highly competitive: they are relatively fast to train and excel at modeling local spectral structure.

## Methodology
### Temporal Memory Attention
Temporal Memory Attention is a methodology implemented in Wang et al. 2021 architecture TMANet for Video Semantic Segmentation (VSS).
In the context of VSS, the TMANet selects T memory frames and a current frame, which are fed into a shared backbone.
A sequential encoding layer further embeed the features to keys and values. 
The Temporal Memory Attention module captures temporal relation between QK, MK and MV , generating an enhanced memory embedding M˜V . The embedding of current frame QV is concatenated with M˜V to generate final segmentation result through a segmentation head.
The figure below shows the implementation of the TMANet for VSS.

![Model Architecture](img/overview.jpg)

In our study, we want to adapt the TMANet for a music genre classification task.
To achieve this, we twisted the TMANet architecture by swapping the segmentation with a classification head.
On top of swapping heads we also explored different backbone architectures to suit the specific nature of our data.
We then fed the architecture songs represented as either, Mel-Spectrograms, Chroma features or a concatenation of both.

### Feature Extraction
As a fundamental feautre to feed to our models, from each audio segment we extracted Mel-Spectrogram and ChromaSTFT.
Details about the pre-processing can be found inside `dataset.py`.
Below are the code snippets for the Mel-Spectrogram and Chroma feature: 

```
# Mel-Spectrogram 
mel_spec = librosa.feature.melspectrogram(
    y=segment, sr=self.sample_rate,
    n_fft=2048, hop_length=512,
    n_mels=128, power=2.0)
```

```
# Chroma feature
chroma = librosa.feature.chroma_stft(y=segment, sr=self.sample_rate,
                                    n_fft=2048, hop_length=512)

```

## Architectures Overview
In this section, we describe the various backbone architectures used in our Temporal Memory Attention (TMA) networks for audio classification tasks. Each architecture instantiates a variant of the TMA model by integrating a different feature extractor in the initial stages of the pipeline, with the goal of examining how backbone design influences temporal modeling and classification performance.
The architectures and their components can respectively be found in  `src/models/models.py ` and  `src/components/`.
Details about the feature extraction can be find inside `dataset.py`.
Inside each model's folder (e.g. inside `dual-bb/training.summary.txt`).
All models follow a common meta-architecture: a convolutional backbone extracts mid-level features from input spectrograms; these are further processed by shared encoding layers to produce key and value representations. The Temporal Memory Attention (TMA) module computes attention-weighted memory contexts using the memory bank of spectrograms, conditioned on a query spectrogram. The aggregated feature map (query + memory context) is then passed to a classification head. The core variations between models lie in the design of the backbone, which significantly influences both feature quality and computational characteristics.

1. **ClassificationTMANet**
Backbone: *ClassificationBackbone*
Design Motivation: This baseline model utilizes a conventional CNN-based audio backbone, optionally augmented with chroma features. It serves as a general-purpose extractor with a balance between representational capacity and model complexity. The architecture is designed to accommodate standard log-mel spectrogram inputs with optional chroma channel integration to support harmonic feature learning.

Use Case: Suited for tasks where both temporal structure and harmonic content are informative, such as music genre or instrument classification.

Use Case: Ideal for resource-constrained environments or large-scale inference tasks where inference speed and model size are key constraints.

2. **ResNetClassificationTMANet**
Backbone: *ResNet18AudioBackbone*
Design Motivation: This architecture employs a full ResNet-18 adapted for spectrogram input modalities. The deeper residual architecture allows for improved feature abstraction and regularization through identity mappings. The final output feature maps are of size 512 channels, enabling robust high-level representations. ResNet50 has proven to yield better results compared with other CNN architectures (e.g. VGG, AlexNet, Inception3) when used in the context of audio classification tasks [2].

Use Case: Suitable for scenarios requiring greater modeling depth, such as fine-grained classification or large-vocabulary audio tagging tasks.

3. **DualBBClassificationTMANet**
Backbone: *DualResNetAudioBackbone*
Design Motivation: This model leverages a dual-branch ResNet-based architecture to process multiple spectrogram types simultaneously (e.g., log-mel and chroma or delta features). Feature streams are fused prior to key/value encoding, enabling the model to learn complementary temporal patterns across modalities.

Use Case: Effective in multimodal spectrogram fusion scenarios, where combining time-frequency representations enhances discriminative power.

Shared Components Across Architectures
Each of the above variants shares the following modules:

Encoding Layers: EncodingLayer instances project backbone feature maps into a lower-dimensional latent space to form keys and values. This shared transformation ensures alignment in feature space across memory and query inputs.

Attention Mechanism: The TemporalMemoryAttention module performs attention across temporal memory slots, where attention weights are computed via dot-product similarity between memory keys and the query key. This module explicitly models temporal dependencies and relevance across the memory set.

Classification Head: ClassificationHead performs final spatial aggregation and produces logits for multi-class classification. It expects concatenated features from the memory context and the query value map, resulting in a feature dimension of 2×𝐶𝑉, where 𝐶𝑉 is the dimensionality of the value projection.

Each model allows for consistent downstream processing and evaluation, enabling rigorous comparison of backbone designs in the context of temporally aware audio classification.

Summary of Architectural Differences

| Model Variant                | Backbone Type | Input Types | Feature Dim. | Strengths                              |
| ---------------------------- | ------------- | ----------- | ------------ | -------------------------------------- |
| `ClassificationTMANet`       | Custom CNN    | Mel, Chroma | Variable     | Balanced, flexible input configuration |
| `ResNetClassificationTMANet` | ResNet-18     | Mel only    | 512          | Deep architecture, high representation |
| `DualBBClassificationTMANet` | Dual ResNet   | Multi-modal | Combined     | Modal fusion, enhanced expressivity    |

Every model is L2 regularized with lambda=0.0001. Data Augmentation techniques such as pitch shift, time stretching and random gain are applied. More details on the data augmentation techniques used in our experiments can be found inside `dataset.py`.

## Experiments
To test our architectures we ran 4 different experiments: 

**Dual-BB**: An implementation of the `DualBBClassificationTMANet`: dual-branch model using mel-spectrogram and chroma features with separate backbones.

**Mel+Chroma**: An implementation of the `ClassificationTMANet`: A single-branch model concatenating mel and chroma features.

**Mel-Only**: An implementation of the `ClassificationTMANet`: A streamlined variant utilizing only mel-spectrogram input.

**Res-Mel**: An implementation of the `ResNetClassificationTMANet`: A residual-style model using mel-spectrogram features with skip connections.

Details about the training results can be found under `results/model/training_summary.npy`
To run the experiments it is sufficient to either run `python training.py --model model_name` or, if on HPC, by executing `sbatch run.job`.
Each model is trained on 100 epochs using a memory sequence of 7 frames. More details on the training hyperparameters can be found in `training.py`.
| Model          | Final Train Acc | Final Val Acc | Best Val Acc | Validation Loss Trends        | Notable Class Accuracies       |
| -------------- | --------------- | ------------- | ------------ | ----------------------------- | ------------------------------ |
| **Dual-BB**    | 82.23%          | 79.00%        | 84.00%       | Stable, steady incline        | Classical (100%), Disco (100%) |
| **Mel+Chroma** | 69.09%          | 71.00%        | 74.00%       | Fluctuating early, stabilized | Disco (100%), Blues (84.62%)   |
| **Mel-Only**   | 72.84%          | 70.00%        | 75.00%       | Gradual improvement           | Pop (88.89%), Hiphop (88.89%)  |
| **Res-Mel**    | 82.48%     | **78.00%    | **80.00%   | Consistent and strong         | Jazz (91.67%), Reggae (83.33%) |

The Dual-BB model achieved the highest best validation accuracy (84.00%), although its performance on the rock class was weak (40%).

The Mel+Chroma model performed less effectively overall, despite perfect accuracy on the disco class.

Mel-Only demonstrated efficient learning with fewer input features, maintaining competitive accuracy across most classes.

The Res-Mel architecture showed robust training behavior, with high training and validation accuracy, especially excelling on jazz and reggae genres.

## Evaluation Results
Here we report the results of the experiments, that can be individually found under `results/model/evaluation_results`
As suggested by the training summaries, **Res-Mel** results in the best performanes in test time. 

| Model          | Test Loss  | Accuracy   | F1 (Macro) | F1 (Weighted) | Best Classes                                    | Worst Classes                 |
| -------------- | ---------- | ---------- | ---------- | ------------- | ----------------------------------------------- | ----------------------------- |
| **Dual-BB**    | 0.6383     | 77.00%     | 0.7569     | 0.7542        | Classical (100%), Metal (100%), Jazz (90%)      | Reggae (25%), Disco (66.67%)  |
| **Mel+Chroma** | 0.7275     | 74.00%     | 0.7292     | 0.7342        | Classical (100%), Metal (100%), Reggae (83.33%) | Disco (41.67%), Country (50%) |
| **Mel-Only**   | 0.6375     | 80.00%     | 0.8002     | 0.7977        | Metal (100%), Jazz (90%), Hiphop (92.31%)       | Country (60%), Rock (60%)     |
| **Res-Mel**    | **0.5108** | **84.00%** | **0.8408** | **0.8388**    | Rock (100%), Metal (100%), Disco (91.67%)       | Reggae (66.67%), Jazz (70%)   |

Analysis on how the model interpret single feature can be found inside `analysis/features_analysis.ipynb`.

## Discussion
The Res-Mel model emerged as the best-performing architecture overall, achieving a test accuracy of 84.00%, the highest macro- and weighted F1-scores (0.8408 and 0.8388, respectively), and robust per-class performance across nearly all genres. Its residual design appears to facilitate deeper feature extraction without degradation, contributing to consistent generalization. Notably, it achieved perfect accuracy on metal and rock genres, with strong performance on blues, disco, and hiphop.

The Dual-BB model achieved the highest best validation accuracy (84.00%) during training, but its test accuracy (77.00%) and macro F1-score (0.7569) were notably lower than Res-Mel's. This drop suggests a possible overfitting effect or limited generalizability. While the dual-branch design was intended to leverage complementary features from mel and chroma representations, its performance did not justify the added architectural complexity. Furthermore, the model struggled with reggae and rock classification, highlighting an inconsistency in feature fusion or memory utilization across classes.

In conclusion, architectures that only took as input Mel-Spectrograms as features outperformed the ones that used both Mel-Spectrograms and Chroma features as input, providing more evidence to the weak utility of Chroma features in audio processing.
More specifically, Mel-Spectrograms only model appear to generalize better on test sets than Mel-Spectrogram + Chroma ones, which appears to lead in overfitting.
Using a ResNet18 as a backbone significantly improved the performances with respect to a vanilla CNN backbone. 
Moreover, it seems that an architecture that handles features of different nature (e.g. ChromaSTFT and Mel-Spectrograms such as in this case), has results in better perforormances than an architecture that process the features all together (Dual-BB Accuracy of 77% vs Mel+Chroma 74%).
Our results showed the promising results of using Temporal Memory Attention for MGC.

## Conclusion and Future Implementations
Research in the context of MGC and audio processing has produced many important results regarding how to treat audio signals and better extract audio features. 
As already shown, choosing which features to use is a non-trivial problem and it can significantly affect the model's performances.
A recent research by (Zhang, Li, 2025) [3] has shown strong performances using a CNN based architecture that combines discrete wavelet transform (DWT), mel frequency cepstral coefficients (MFCC), and short-time fourier transform (STFT).
Their architecture also uses three different backbones for each feature and then uses the Capuchin Search Algorithm (CapSA; Ali et al. 2022) to find the best hyperparameters for each CNN backbone.
This approach ended in a 96.07% accuracy on the GTZAN benchmark.
In the future, we can consider implementing in our TMA-based architecture both the same set of features used in Zhang, Li 2025 and CapSA to optimize our model.
Other possible considerations are to be made in the filter sizes of our CNN backbones and embedding layers.


## References

[1] Temporal Memory Attention for Video Semantic Segmentation Hao Wang, Weining Wang, Jing Liu (2021) https://doi.org/1048550 arXiv.2102.08643

[2] CNN Architectures for Large-Scale Audio Classification Shawn Hershey et al. (2016) https://doi.org/10.48550/arXiv.1609.09430

[3] Zhang, Y., Li, T. Music genre classification with parallel convolutional neural networks and capuchin search algorithm. Sci Rep 15, 9580 (2025). https://doi.org/10.1038/s41598-025-90619-7

[4] Ali et al. (2022) https://doi.org/10.3389/fenrg.2022.1028816




