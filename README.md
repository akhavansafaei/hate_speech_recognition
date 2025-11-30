# Hate Speech Detection on Social Media Using AI

A comprehensive machine learning project for detecting hate speech and offensive language on social media platforms (particularly Twitter) using state-of-the-art transformer models including BERT, RoBERTa, and BERTweet.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models & Methodology](#models--methodology)
- [Dataset](#dataset)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Future Work](#future-work)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Overview

This project focuses on detecting hate speech and offensive language on social media platforms using advanced Natural Language Processing (NLP) models. Two training strategies were implemented and compared:

1. **Partial Fine-tuning**: Freezing transformer layers and training only the final classification layer (TensorFlow implementation)
2. **Full Fine-tuning**: Fine-tuning the entire model end-to-end (PyTorch implementation)

Results demonstrated the superior performance of fully fine-tuned models, with **RoBERTa achieving the best outcomes**. The project provides a foundation for enhancing online safety through automated hate speech detection.

## Features

- 🎯 Multi-class classification: hate speech, offensive language, and neutral content
- 🔄 Comparison of two training strategies: partial vs. full fine-tuning
- 📊 Comprehensive evaluation using accuracy, precision, recall, and F1 score
- 🧹 Complete data preprocessing and exploratory data analysis pipeline
- 🤖 Implementation using both TensorFlow and PyTorch frameworks
- 📈 Visualization and analysis of model performance

## Project Structure

```
hate_speech_recognition/
├── hate_speech_recognition_eda_preprocess.ipynb  # EDA, preprocessing, and dataset splitting
├── hate_speech_recognition_tf.ipynb              # TensorFlow implementation (partial fine-tuning)
├── hate_speech_recognition_pytorch.ipynb         # PyTorch implementation (full fine-tuning)
├── train.csv                                     # Training dataset
├── val.csv                                       # Validation dataset
├── test.csv                                      # Test dataset
├── complete report/                              # Detailed project report
├── short report/                                 # Summary report
├── description.md                                # Project file descriptions
├── LICENSE                                       # MIT License
└── README.md                                     # This file
```

### File Descriptions

**`hate_speech_recognition_eda_preprocess.ipynb`**
- Exploratory Data Analysis (EDA) to understand dataset structure
- Data preprocessing and cleaning
- Dataset splitting into train/validation/test sets
- Exports processed data to CSV files

**`hate_speech_recognition_tf.ipynb`**
- TensorFlow/Keras implementation
- Strategy 1: Freezing transformer layers, training only final classification layer
- Model training and evaluation

**`hate_speech_recognition_pytorch.ipynb`**
- PyTorch implementation
- Strategy 2: Full fine-tuning of transformer models
- Comprehensive model training and evaluation

## Installation

### Prerequisites
- Python 3.7+
- Jupyter Notebook or JupyterLab
- CUDA-compatible GPU (recommended for faster training)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/akhavansafaei/hate_speech_recognition.git
cd hate_speech_recognition
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**

For TensorFlow implementation:
```bash
pip install tensorflow transformers pandas numpy scikit-learn matplotlib seaborn jupyter
```

For PyTorch implementation:
```bash
pip install torch transformers pandas numpy scikit-learn matplotlib seaborn jupyter
```

Or install both:
```bash
pip install tensorflow torch transformers pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Usage

### 1. Data Preprocessing (Start Here)

Open and run the preprocessing notebook:
```bash
jupyter notebook hate_speech_recognition_eda_preprocess.ipynb
```

This notebook will:
- Load and explore the raw dataset
- Perform data cleaning and preprocessing
- Split data into train/validation/test sets
- Save processed datasets as CSV files

### 2. Model Training and Evaluation

#### TensorFlow Implementation (Partial Fine-tuning)
```bash
jupyter notebook hate_speech_recognition_tf.ipynb
```

#### PyTorch Implementation (Full Fine-tuning)
```bash
jupyter notebook hate_speech_recognition_pytorch.ipynb
```

Each notebook contains:
- Model architecture definition
- Training loop with progress tracking
- Evaluation metrics and visualizations
- Model performance analysis

## Models & Methodology

### Transformer Models Used
- **BERT** (Bidirectional Encoder Representations from Transformers)
- **RoBERTa** (Robustly Optimized BERT Pretraining Approach)
- **BERTweet** (BERT model pre-trained on Twitter data)

### Training Strategies

**Strategy 1: Partial Fine-tuning (TensorFlow)**
- Freeze all transformer layers
- Train only the final classification layer
- Faster training, lower computational cost
- Good for smaller datasets or limited resources

**Strategy 2: Full Fine-tuning (PyTorch)**
- Fine-tune all model parameters
- Higher computational cost
- **Better performance** - particularly with RoBERTa
- Recommended for optimal results

## Dataset

The project uses a Twitter dataset with three classification labels:
- **Hate Speech**: Content containing hate speech
- **Offensive Language**: Offensive but not hate speech
- **Neither**: Neutral content

Dataset splits:
- Training set: `train.csv`
- Validation set: `val.csv`
- Test set: `test.csv`

## Results

The fully fine-tuned models (Strategy 2) demonstrated superior performance:
- **RoBERTa achieved the best overall performance**
- Comprehensive evaluation using accuracy, precision, recall, and F1 score
- Detailed results and analysis available in the project reports

Refer to the `complete report/` and `short report/` directories for detailed performance metrics and analysis.

## Technologies Used

- **Deep Learning Frameworks**: TensorFlow, PyTorch
- **NLP Library**: Hugging Face Transformers
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Evaluation**: Scikit-learn
- **Development**: Jupyter Notebook

## Keywords

Hate speech, NLP, social media, transformers, Twitter, deep learning, BERT, RoBERTa, BERTweet, text classification, offensive language detection

## Future Work

- 🌍 Integration with multilingual datasets for broader application
- 📊 Training on larger and more diverse datasets for improved generalization
- 🚀 Real-world deployment as API or web service
- 🔍 Enhanced model interpretability and explainability
- ⚡ Model optimization for faster inference
- 🔄 Real-time hate speech detection capabilities

## Contributing

Contributions are welcome! If you'd like to contribute to this project:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please ensure your contributions:
- Follow the existing code style
- Include appropriate documentation
- Add tests where applicable

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Alireza Akhavan Safaei**
- 📧 Email: alirezaakhavansafaei@gmail.com
- 🌐 Website: studylab.ir

For questions, suggestions, or issues, please feel free to:
- Open an issue on GitHub
- Contact via email
- Visit the website for more information

---

⭐ If you find this project helpful, please consider giving it a star!
