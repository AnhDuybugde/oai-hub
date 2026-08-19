# AI Olympic Starter

Reusable, Colab-first baseline notebooks for CV and NLP competitions. Each notebook is self-contained: helper functions live in the notebook, and no import from `src/`, `utils.py`, or another project file is required. See [TASK_INDEX.md](TASK_INDEX.md) for the problem-to-notebook decision map.

## Workflow

1. Identify the domain and task.
2. Open the closest notebook and edit its second cell (`CONFIG`).
3. Set `use_demo_data=False`, update paths, columns, labels, metric, and submission schema.
4. Keep `quick_mode=True` to validate loading, training, metric, checkpoints, inference, and `submission.csv`.
5. Check the explicit assertions in **Validate Submission Format**.
6. Set `quick_mode=False`, tune the isolated model/metric sections, and iterate.

| Domain | Problem | Notebook |
|---|---|---|
| CV | EDA / visualization | `CV/00_cv_eda_visualization.ipynb` |
| CV | Image classification | `CV/01_image_classification.ipynb` |
| CV | Multi-label classification | `CV/02_multilabel_classification.ipynb` |
| CV | Object detection | `CV/03_object_detection.ipynb` |
| CV | Semantic segmentation | `CV/04_semantic_segmentation.ipynb` |
| CV | Instance segmentation | `CV/05_instance_segmentation.ipynb` |
| CV | Keypoint / pose estimation | `CV/06_keypoint_pose_estimation.ipynb` |
| CV | Image regression | `CV/07_image_regression.ipynb` |
| CV | Metric learning / similarity | `CV/08_metric_learning_similarity.ipynb` |
| CV | OCR text recognition | `CV/09_ocr_text_recognition.ipynb` |
| CV | Image retrieval | `CV/10_image_retrieval.ipynb` |
| CV | Anomaly detection | `CV/11_anomaly_detection.ipynb` |
| NLP | EDA / visualization | `NLP/00_nlp_eda_visualization.ipynb` |
| NLP | Text classification / sentiment | `NLP/01_text_classification_sentiment.ipynb` |
| NLP | Multi-label text classification | `NLP/02_multilabel_text_classification.ipynb` |
| NLP | NER / token classification | `NLP/03_ner_token_classification.ipynb` |
| NLP | Text pair classification | `NLP/04_text_pair_classification.ipynb` |
| NLP | Text regression | `NLP/05_text_regression.ipynb` |
| NLP | Extractive question answering | `NLP/06_extractive_question_answering.ipynb` |
| NLP | Sequence labeling | `NLP/07_sequence_labeling.ipynb` |
| NLP | Text generation | `NLP/08_text_generation.ipynb` |
| NLP | Semantic similarity | `NLP/09_semantic_similarity.ipynb` |
| NLP | Information retrieval / ranking | `NLP/10_information_retrieval_ranking.ipynb` |
| NLP | Multiple-choice QA | `NLP/11_multiple_choice_qa.ipynb` |

Outputs default to `/content/outputs/` with `checkpoints/best_model.pt`, `checkpoints/last_model.pt`, predictions, and `submission.csv`.

The detection notebook uses `[x_min, y_min, x_max, y_max]`; adapt its annotation parser and output schema to the competition. The segmentation notebook includes tested RLE helpers. Transformer model names and tokenization hooks are exposed in `CONFIG`; the lightweight demo path keeps smoke tests fast and offline.
