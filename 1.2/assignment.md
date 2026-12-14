
## Assignment

 ![](https://assignment.itslearning.com/Content/Images/element_file24.png)2 file(s)**Hide assignment description**

# Part 1

**Objective:**
The goal of this assignment is to brainstorm potential AI opportunities and create a clearly defined problem statement relevant to your chosen domain or area of interest. You will work in your groups to identify AI-driven solutions, evaluate feasibility, and prepare a concise proposal.

**Instructions:**

1. **In Your Groups:**
   * Work with groupmates to encourage collaboration and idea exchange.
2. **Brainstorm Ideas:**
   * Select a domain or topic you’re familiar with or interested in (e.g., education, healthcare, retail, logistics).
   * Generate at least two "How might we...?" questions. These should aim to address potential opportunities for AI. For example:
     * *How might we personalize learning paths for students in remote areas?*
     * *How might we predict machine failures in a factory using sensor data?*
3. **Select Your Best Idea:**
   * As a group, agree on the question that feels most relevant or impactful.
   * Example Problem Statement: *We aim to predict student disengagement early by analyzing online activity logs, enabling timely interventions.*
4. **Write a Short Problem Statement:**
   * Develop a concise, 1–2 sentence problem statement that pinpoints your data sources and desired outcome.
   * Example: *How might we use historical sales and customer data to accurately forecast demand and reduce inventory overstock?*
5. **Evaluate Feasibility:**
   * For your chosen problem statement, identify at least one feasibility consideration. Focus on these areas:
     * **Data Check:** Where will the data come from? Is it accessible?
     * **Complexity Check:** Does the problem require advanced AI techniques or simpler solutions?
     * **ROI Check:** Who benefits? Is the impact meaningful enough to justify resources?
     * **Ethical Check:** Are privacy and sensitive information handled responsibly?
6. **Document Your Work:**
   * Summarize your findings in the following format:
     * **HMW Question:** The "How might we...?" question.
     * **Problem Statement:** Your final, refined problem statement.
     * **Feasibility Note:** A short note on data, complexity, ROI, or ethical considerations.

**Tools and Resources:**

* Use collaborative tools like  **Miro** ,  **MURAL** , or **Google Jamboard** to share and refine ideas.
* Sketch simple diagrams with tools like **PUML** (eg. online  **PlantText** ) if applicable.
* Refer to resources like ChatGPT or other AI tools for real-time suggestions but ensure authorshipness and domain accuracy.

---

# Part 2

To expand on your understanding of data exploration and demonstrate your ability to work with datasets, you are tasked with identifying and analyzing datasets related to your group’s chosen problem statement.

### Instructions for Extension Task:

1. **Search and Select Datasets** :

* Search online and select at least **two or three related datasets** relevant to your group's problem statement.
* Suggested sources include:
  * [Kaggle Datasets](https://www.kaggle.com/datasets)
  * [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php)
  * [Google Dataset Search](https://datasetsearch.research.google.com/)
* Ensure the datasets align with your problem and contain information that can address your AI goals.

1. **Dataset Evaluation** :

* For each dataset:
  * **Explore and Describe** : Identify the dataset's structure, data types (numeric, categorical, text), and features.
  * **Label Check** : Determine if the dataset contains labels suitable for supervised learning or if additional labeling is required.
  * **Suitability Assessment** : Evaluate if the dataset is appropriate for your task.
* Document any limitations or challenges, such as missing data, noise, or bias.

1. **Quality Assessment and Cleaning** :

* Examine the quality of each dataset by identifying:
  * Missing values.
  * Duplicates.
  * Inconsistent formats or outliers.
* Apply or demonstrate how you would apply **data cleaning techniques** to improve the dataset. For example:
  * Fill missing values.
  * Remove duplicates.
  * Normalize or standardize numerical values.
  * Handle categorical encoding.

1. **Programming Component** :

* Use a programming language (e.g., Python) to analyze the datasets. Suggested steps include:
  * Loading and previewing the datasets (e.g., using Pandas or NumPy).
  * Calculating basic statistics and generating visualizations to understand trends.
  * Implementing data cleaning techniques for identified issues.
* Example Python libraries: Pandas, Matplotlib, Seaborn, scikit-learn.

1. **Submission Requirements** :

* Submit a report summarizing your findings for each dataset. The report should include:
  * Dataset descriptions (including sources and structure).
  * Label availability and suitability for your task.
  * Identified issues and applied/planned cleaning techniques.
  * Insights gained from data exploration.
* **Include a code snippet with screenshots of output and the results showcasing your work with the datasets.**
* Name your submission file as `GroupName_DatasetEvaluation`.

---

# Part 3: Integrating Ethical Considerations & Responsible AI

As you continue refining your AI project idea and exploring datasets, it is crucial to consider the ethical and legal aspects from the outset. Drawing on the content and examples presented in our slides under **“The importance of Responsible AI”** and **“Core Ethical and Legal Aspects of AI,”** please incorporate the following elements into your project proposal and data exploration activities:

1. **Identify an Ethical Risk Specific to Your Project**
   * Pinpoint at least one potential ethical challenge your AI solution may face (e.g., bias, privacy, transparency).
   * Briefly explain how or why this risk might arise in the context of your chosen domain (education, healthcare, etc.).
   * **Example** : A recommendation system might inadvertently exclude certain demographic groups if the training data lacks representation.
2. **Assess the Severity and Likelihood of That Risk**
   * Refine your “Feasibility Check” from Part 1 to include an  **Ethical Risk Assessment** .
   * You may use a simple 2×2 matrix or any structured approach to classify each risk by likelihood and impact.
3. **Propose Mitigation Strategies**
   * For each ethical risk, describe at least one **practical** measure to reduce or remove it. Examples include:
     * **Bias** : Improving diversity in your dataset, applying fairness metrics (e.g., Microsoft Fairlearn).
     * **Privacy** : Anonymizing sensitive data, storing data securely, or incorporating user consent flows.
     * **Transparency** : Implementing explainable AI (XAI) methods like LIME or SHAP.
   * **Tip** : Refer to the “Responsible AI Toolkits” and “Best Practices Checklist for Ethical AI” slides for ideas.
4. **Embed Ethical Checkpoints in Your Workflow**
   * Outline how you plan to monitor and update your AI solution throughout development.
   * Provide short notes on:
     * **Data Governance** : Evaluate if your datasets might contain protected attributes or personal identifiers.
     * **Regulatory Compliance** : Mention any key regulations (e.g., GDPR, CCPA) that might apply if this were a real-world deployment.
5. **Documentation**
   * Add a new section to your group’s project documentation (at least 1–2 pages or equivalent) titled “Ethical Considerations,” covering:
     1. **Identified Ethical Risk** (or risks)
     2. **Risk Severity & Probability**
     3. **Mitigation Approach** (technical/organizational)
     4. **Plan for Ongoing Oversight** (human-in-the-loop, audits, data reviews, etc.)
6. **Optional Table Template**
   * To organize your thoughts, you may use a simple table like this (add rows as needed):

| **Ethical Risk**     | **Likelihood** | **Impact** | **Mitigation Strategy**                         | **Relevant Tools/Refs**                                                                      |
| -------------------------- | -------------------- | ---------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| E.g., Bias in image data   | High                 | Moderate         | Use more diverse image sets, apply fairness audits    | [FairlearnonGitHub](https://github.com/fairlearn/fairlearn)                                         |
| E.g., Privacy in user logs | Medium               | High             | Encrypt data at rest, anonymize PII, comply with GDPR | [GDPROverview](https://ec.europa.eu/info/law/law-topic/data-protection/eu-data-protection-rules_en) |

7. **Deliverable**
   * Merge this Ethical Considerations section with your overall project proposal (from Parts 1 and 2).
   * Submit it alongside your data exploration report, clearly marking where you have addressed ethical and legal concerns.

---

### **Why This Matters**

* **Responsible AI Deployment** : Incorporating ethics from the start helps avoid costly reworks or public controversies.
* **Future-Proofing** : Understanding emerging laws (e.g., EU AI Act) protects your solution from legal or regulatory complications.
* **Higher Project Value** : Stakeholders trust your AI solution more when they see clear guidelines on bias, transparency, and user rights.

### **Resources & References**

* **Slides** : Review “The importance of responsible AI,” “Core Ethical and Legal Aspects of AI,” and “Activity” frames.
* **Additional Reading** (from the slides or official sources):
  * [Clearview AI Controversy, The Guardian](https://www.theguardian.com/technology/...)
  * [Algorithmic Impact Assessments and Accountability](https://dl.acm.org/doi/10.1145/3442188.3445935)
  * [Google Perspective API Case Study](https://current.withgoogle.com/the-current/toxicity/case-studies/)
  * [OECD AI Principles Overview](https://oecd.ai/en/)

Use these references to gain deeper insights and examples for tackling ethics in your AI project.
