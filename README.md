# skillme-ml-internship
VisionAI — Handwritten Digit Recognition

An end-to-end computer vision project built during my 4-week Machine Learning internship at SkillMe. It starts with classical scikit-learn baselines (KNeighborsClassifier and SVC) and scales up to a Keras Convolutional Neural Network (CNN) served in an interactive Gradio web app.

Weekly Progress

• Week 1 — Baseline Classification: Explored the scikit-learn 8×8 digits dataset (1,797 images) and tuned KNeighborsClassifier across k = 1, 3, 5, 9, reaching 98.61% test accuracy at k = 5.
• Week 2 — Model Comparison & MNIST Scaling: Benchmarked LogisticRegression, KNeighborsClassifier, SVC, and RandomForestClassifier with 5-fold cross-validation (SVC led at 98.61%), checked StandardScaler in a Pipeline, inspected misclassifications, and trained SVC on normalized 28×28 MNIST images (digit_model.joblib).
• Week 3 — Gradio Web Interface: Built app.py with a live sketchpad and image-upload option, handling grayscale conversion, 28×28 resizing, background inversion, normalization, and error checks for blank canvases or invalid files.
• Week 4 — Keras CNN & Live Model Comparison: Trained a 2-block Conv2D + MaxPooling2D CNN on MNIST (digit_cnn.keras), added a dropdown in Gradio to switch between SVC and the CNN, and tested both models on 20 hand-drawn digits.

Results Comparison


Model	Dataset	MNIST Test Accuracy	Real-World Sketchpad (20 Digits)
KNeighborsClassifier (k=5)
	Scikit-Learn Digits (8×8)	98.61%	—
Scikit-Learn SVC
	MNIST (10k subset, 28×28)	96.75%	14 / 20 (70%)
Keras 2-Block CNN
	Full MNIST (60k, 28×28)	99.05%	18 / 20 (90%)


Takeaway from real-world testing: The Keras CNN handles freehand mouse and touchpad drawings noticeably better than SVC. Convolutional filters pick up stroke shapes even when a digit is slightly off-center or tilted, whereas SVC expects tighter pixel alignment.

How to Run Locally

1. Clone the repository:bash
git clone https://github.com/atharvarajput1112007-svg/skillme-ml-internship.git
cd skillme-ml-internship
Use code with caution.
2. Install the required packages:bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow gradio pillow joblib
Use code with caution.
3. Start the Gradio app:bash
python Week3_Gradio_App/app.py
Use code with caution.
4. Open http://127.0.0.1:7860 in your browser, pick either Keras CNN or Scikit-Learn SVC from the dropdown, and draw or upload a digit.

Repository Structure

• Week1_Image_Classifier/WEEK1_TASK.ipynb — KNN digit classification and k tuning
• Week2_Model_Comparison/WEEK2_TASK.ipynb — 5-fold CV comparison, error gallery, and MNIST SVC training
• Week3_Gradio_App/WEEK3_TASK.ipynb — Preprocessing verification on MNIST test samples
• Week3_Gradio_App/app.py — Interactive Gradio app with SVC vs. CNN model switcher
• Week4_Final_Project/WEEK4_TASK.ipynb — 2-block Keras CNN training, accuracy curve, and final results table

Future Improvements

• Data Augmentation: Add slight random rotations and shifts during CNN training to handle tilted or off-center handwriting even better.
• Bounding-Box Centering: Automatically crop around the drawn digit and center it inside the 28×28 grid before prediction.
• Multi-Digit Recognition: Use OpenCV contour detection to split and classify multi-digit numbers in a single image.