cd "$HOME/Desktop/lvlm-writer-yagmur"

cat > README.md <<'EOF'
# LVLM-Writer

Large Vision-Language Models for Writer Verification

Senior Design Project — CNG 491/492
Middle East Technical University Northern Cyprus Campus

## Project Overview

LVLM-Writer is a research-based software application that
investigates the use of pretrained Large Vision-Language Models
(LVLMs) for handwriting writer verification.

The system compares two handwriting images and determines
whether they were written by the same person or by different
people.

Researchers can perform experiments using different models,
prompting strategies, and handwriting verification pairs.

## Key Features

- Handwriting dataset processing and validation
- Genuine and impostor pair generation
- Fixed-task and cross-condition verification
- Support for multiple vision-language models
- Three zero-shot prompting strategies
- Saved and reusable verification pair sets
- Handwriting pair preview
- Experiment history and progress tracking
- Experiment comparison
- Performance metric calculation
- Confusion matrix
- Model-generated similarity scores
- AI-generated handwriting comparison explanations
- Similarity score distribution graphs
- Excel and HTML report generation
- Separate User and Researcher Portals

## Supported Models

| Model | Backend |
|---|---|
| Qwen3-VL-8B-Instruct-4bit | MLX-VLM |
| Qwen2.5-VL-7B-Instruct | LM Studio |
| Qwen3.5-9B | LM Studio |

## Prompting Strategies

| Strategy | Description |
|---|---|
| Standard Zero-shot | Direct writer verification without example pairs |
| Zero-shot CoT | Guided examination and comparison of handwriting features |
| Detailed Zero-shot CoT | Detailed comparison with a decision, explanation, and similarity score |

## System Structure

    LVLM-Writer/
    ├── dataset_processing/
    ├── pair_generation/
    ├── models/
    ├── prompting/
    ├── experiments/
    ├── excel_reports/
    ├── routes/
    ├── templates/
    ├── static/
    ├── app.py
    └── README.md

## Technologies

- Python
- Flask
- HTML and CSS
- JavaScript
- MLX-VLM
- LM Studio
- Hugging Face

## Performance Evaluation

The system supports the following evaluation measures:

- Accuracy
- False Acceptance Rate (FAR)
- False Rejection Rate (FRR)
- Equal Error Rate (EER), when suitable threshold scores are available
- Prediction coverage
- Confusion matrix

## Preliminary Test Results

Nine model and prompting strategy combinations were tested
using the same saved set of four handwriting verification
pairs, including two genuine and two impostor pairs.

| Model | Prompting Strategy | Accuracy | FAR | FRR | Coverage |
|---|---|---:|---:|---:|---:|
| Qwen3-VL | Standard Zero-shot | 50% | 100% | 0% | 100% |
| Qwen3-VL | Zero-shot CoT | 50% | 100% | 0% | 100% |
| Qwen3-VL | Detailed Zero-shot CoT | 50% | 100% | 0% | 100% |
| Qwen2.5-VL | Standard Zero-shot | 75% | 50% | 0% | 100% |
| Qwen2.5-VL | Zero-shot CoT | 50% | 100% | 0% | 100% |
| Qwen2.5-VL | Detailed Zero-shot CoT | 50% | 100% | 0% | 100% |
| Qwen3.5-9B | Standard Zero-shot | 50% | 100% | 0% | 100% |
| Qwen3.5-9B | Zero-shot CoT | 75% | 50% | 0% | 100% |
| Qwen3.5-9B | Detailed Zero-shot CoT | 50% | 100% | 0% | 100% |

All nine experiments completed with valid predictions for
all four pairs.

These results represent preliminary functional testing,
not a final performance benchmark. Larger experiments are
required to evaluate writer verification performance.

## Dataset

The project uses a private handwriting dataset.

The dataset, handwriting images, model weights, and
generated experimental results are not included in this
public repository.

## Running the Application

Clone the repository:

    git clone https://github.com/ymrgk/LVLM-Writer.git
    cd LVLM-Writer

A configured Python environment, the authorized dataset,
and the selected local model are required.

For an existing LVLM-Writer Conda environment:

    conda activate lvlm-writer
    python app.py

Open the local address displayed in the terminal.

For LM Studio models, the local model server must also
be running. The application uses the configured local
server at port 1234.

The MLX model requires a compatible Apple Silicon environment.

A complete dependency specification is not yet included
in this repository.

## Current Limitations

- Model performance requires further evaluation.
- Preliminary experiments use a small verification pair set.
- Model-generated similarity scores are not calibrated
  verification probabilities.
- EER was not calculated in the preliminary tests.
- Local inference speed depends on available hardware.

## Project Status

CNG 491 prototype development and preliminary testing.

Further research, evaluation, and improvements are planned
for CNG 492.

## Project Team

- Yağmur Gök
- Melis Kahyaoğlu
- Melis Duman
- Kaan Kırgıl

## Implementation Contributions

### Yağmur Gök

- Development of the initial integrated LVLM-Writer prototype
- Dataset processing and validation modules
- Initial verification pair generation modules
- MLX-based model integration
- Initial zero-shot prompting implementation
- Experiment execution and verification infrastructure
- Initial User and Researcher Portal implementation
- Performance metrics and reporting infrastructure
- Integration of team updates
- Debugging and final prototype testing
- Validation of all nine model and prompting combinations

### Melis Kahyaoğlu

- Initial LVLM pilot experiments
- Additional prompting strategies and model integration
- Experiment management enhancements
- Similarity scores and AI-generated explanations
- Extended reporting and User Portal features

### Melis Duman

- Object-oriented handwriting pair generation implementation

The contributions listed above describe documented
implementation work and are not an exhaustive record
of all research, design, and team activities.

EOF

git diff -- README.md
