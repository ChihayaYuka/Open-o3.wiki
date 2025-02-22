## o3 Reasoning Framework Wiki

### 1. Introduction

The `o3` Reasoning Framework is a sophisticated tool designed for advanced reasoning tasks, leveraging large language models and statistical analysis to provide robust and reliable solutions. It integrates information theory, topological data analysis (TDA), and machine learning techniques to enhance the quality of generated answers.

### 2. Core Concepts

*   **Reasoning Engine**: The heart of the `o3` framework, responsible for generating and validating answers based on input queries.
*   **Information Theory**: Utilized to measure the uncertainty and shared information between the input prompt and generated answers.
*   **Topological Data Analysis (TDA)**: Employed to refine clustering results and filter noise, enhancing the accuracy of answer selection.
*   **Statistical Validation**: Includes Kolmogorov-Smirnov (KS) tests and Kullback-Leibler (KL) divergence to ensure the quality and relevance of generated answers.
*   **Spectral Clustering and Borda Count**: Used for voting and selecting the best answer from a pool of candidates.

### 3. Architecture

The `o3` framework consists of the following key components:

*   **Language Model**: Uses `meta-llama/Meta-Llama-3-8B` for generating answers.
*   **Tokenizer**: Uses `meta-llama/Meta-Llama-3-8B` tokenizer for processing text.
*   **Validator**: Uses `BertForSequenceClassification` for semantic validation of generated answers.
*   **Statistical Analysis Modules**: Includes functions for calculating Shannon entropy, joint entropy, mutual information, and performing statistical tests.
*   **TDA Module**: Integrates the `gudhi` library for topological data analysis.
*   **Hyperparameter Optimization**: Employs random search to optimize the `temperature` and `top_p` parameters for answer generation.

### 4. Class `o3`

#### 4.1. Initialization (`__init__`)

*   **Purpose**: Initializes the `o3` instance with the specified configuration.
*   **Parameters**:

    *   `system_prompt` (Optional[str]): A system prompt used to construct the reasoning context (e.g., λ-calculus template).
    *   `device` (str): The device to run the model on, either "cuda" or "cpu".
    *   `enable_tda` (bool): Whether to enable Topological Data Analysis (TDA).
    *   `tda_persistence_threshold` (float): Persistence threshold in TDA for filtering noise clusters.
    *   `save_results` (bool): Whether to save the generated results to a file.
    *   `result_dir` (str): The directory to save the results.
*   **Example**:

    ```python
    reasoner = o3(system_prompt="You are a helpful reasoning assistant.",
                 enable_tda=True, save_results=True, result_dir="./results")
    ```

#### 4.2. Methods

*   **`compute_shannon_entropy(text: str) -> float`**

    *   **Purpose**: Computes the Shannon entropy of the input text, reflecting the uncertainty of the text information.
    *   **Parameters**:
        *   `text` (str): Input string.
    *   **Returns**: Shannon entropy value (float).
    *   **Example**:

        ```python
        entropy = reasoner.compute_shannon_entropy("example text")
        print(f"Shannon Entropy: {entropy}")
        ```

*   **`compute_joint_entropy(text1: str, text2: str) -> float`**

    *   **Purpose**: Computes the joint entropy of two texts, reflecting the uncertainty of their combined information.
    *   **Parameters**:
        *   `text1` (str): The first text.
        *   `text2` (str): The second text.
    *   **Returns**: Joint entropy value (float).
    *   **Example**:

        ```python
        joint_entropy = reasoner.compute_joint_entropy("text1", "text2")
        print(f"Joint Entropy: {joint_entropy}")
        ```

*   **`compute_mutual_information(text1: str, text2: str) -> float`**

    *   **Purpose**: Computes the mutual information between two texts, measuring the amount of information they share.
    *   **Parameters**:
        *   `text1` (str): The first text.
        *   `text2` (str): The second text.
    *   **Returns**: Mutual information value (float).
    *   **Example**:

        ```python
        mutual_info = reasoner.compute_mutual_information("text1", "text2")
        print(f"Mutual Information: {mutual_info}")
        ```

*   **`probability_distribution(text: str) -> np.ndarray`**

    *   **Purpose**: Calculates the probability distribution (normalized histogram) of characters in the text.
    *   **Parameters**:
        *   `text` (str): Input text.
    *   **Returns**: Probability distribution array (np.ndarray).
    *   **Example**:

        ```python
        distribution = reasoner.probability_distribution("example text")
        print(f"Probability Distribution: {distribution}")
        ```

*   **`compute_confidence_interval(data: List[float], confidence: float = 0.95) -> Tuple[float, float]`**

    *   **Purpose**: Computes the confidence interval for the mean of the data (based on the t-distribution).
    *   **Parameters**:
        *   `data` (List[float]): List of numerical values.
        *   `confidence` (float): Confidence level, default is 0.95.
    *   **Returns**: Tuple containing the lower and upper bounds of the confidence interval.
    *   **Example**:

        ```python
        interval = reasoner.compute_confidence_interval([1.0, 2.0, 3.0])
        print(f"Confidence Interval: {interval}")
        ```

*   **`perform_statistical_tests(sample: List[float]) -> Dict[str, float]`**

    *   **Purpose**: Performs basic statistical tests on the sample data, such as normality and mean tests.
    *   **Parameters**:
        *   `sample` (List[float]): Numerical sample data.
    *   **Returns**: Dictionary containing statistical metrics.
    *   **Example**:

        ```python
        stats_result = reasoner.perform_statistical_tests([1.0, 2.0, 3.0])
        print(f"Statistical Test Results: {stats_result}")
        ```

*   **`_complexity_scaling(text: str) -> int`**

    *   **Purpose**: Estimates the number of answers to generate based on the complexity of the text.
    *   **Parameters**:
        *   `text` (str): Input prompt text.
    *   **Returns**: Number of answers to generate (int).
    *   **Note**: This method is intended for internal use.

*   **`_latin_hypercube_sampling(n: int) -> torch.Tensor`**

    *   **Purpose**: Generates a parameter matrix using Latin Hypercube Sampling.
    *   **Parameters**:
        *   `n` (int): Number of parameter pairs to generate.
    *   **Returns**: Parameter matrix (torch.Tensor).
    *   **Note**: This method is intended for internal use.

*   **`_ks_test_validation(prompt: str, answer: str) -> bool`**

    *   **Purpose**: Evaluates the token distribution of the generated answer using the Kolmogorov-Smirnov test.
    *   **Parameters**:
        *   `prompt` (str): Input prompt (not used, but kept for interface extension).
        *   `answer` (str): Generated answer text.
    *   **Returns**: True if the KS test passes; False otherwise.
    *   **Note**: This method is intended for internal use.

*   **`_validate_with_kl(prompt: str, answer: str) -> bool`**

    *   **Purpose**: Performs self-censorship on the generated answer using Kullback-Leibler divergence.
    *   **Parameters**:
        *   `prompt` (str): Original input prompt text.
        *   `answer` (str): Generated answer text.
    *   **Returns**: True if the KL divergence is below the threshold; False otherwise.
    *   **Note**: This method is intended for internal use.

*   **`_generate_with_retry(prompt: str, params: torch.Tensor, max_retries: int = 3) -> List[str]`**

    *   **Purpose**: Generates answers using a Markov Chain Monte Carlo (MCMC) mechanism.
    *   **Parameters**:
        *   `prompt` (str): Input prompt text.
        *   `params` (torch.Tensor): Parameter pairs tensor, each row represents (temperature, top_p).
        *   `max_retries` (int): Maximum number of retries per parameter set.
    *   **Returns**: List of valid answers.
    *   **Note**: This method is intended for internal use.

*   **`_spectral_borda_voting(answers: List[str]) -> str`**

    *   **Purpose**: Uses spectral clustering and Borda count to vote on candidate answers.
    *   **Parameters**:
        *   `answers` (List[str]): List of candidate answers.
    *   **Returns**: The best answer string.
    *   **Note**: This method is intended for internal use.

*   **`_tda_cluster_refinement(embeddings: np.ndarray, initial_labels: np.ndarray) -> np.ndarray`**

    *   **Purpose**: Refines spectral clustering results using Topological Data Analysis (TDA).
    *   **Parameters**:
        *   `embeddings` (np.ndarray): Semantic embeddings array of the answers.
        *   `initial_labels` (np.ndarray): Initial clustering labels.
    *   **Returns**: Optimized clustering labels array.
    *   **Note**: This method is intended for internal use.

*   **`_plot_token_histogram(text: str, title: str = "Token Distribution") -> None`**

    *   **Purpose**: Plots a histogram of the token distribution of the input text.
    *   **Parameters**:
        *   `text` (str): Input text.
        *   `title` (str): Chart title.
    *   **Note**: This method is intended for internal use.

*   **`_save_results(results: Dict[str, Any]) -> None`**

    *   **Purpose**: Saves the results to a file in JSON format.
    *   **Parameters**:
        *   `results` (Dict[str, Any]): Dictionary containing the results information.
    *   **Note**: This method is intended for internal use.

*   **`hyperparameter_search(prompt: str, param_grid: Dict[str, List[float]], num_trials: int = 10) -> Tuple[float, float]`**

    *   **Purpose**: Performs hyperparameter optimization for (temperature, top_p) parameter combinations.
    *   **Parameters**:
        *   `prompt` (str): Input prompt text.
        *   `param_grid` (Dict[str, List[float]]): Dictionary containing value lists for 'temperature' and 'top_p'.
        *   `num_trials` (int): Number of trials.
    *   **Returns**: Best (temperature, top_p) parameter combination.
    *   **Example**:

        ```python
        param_grid = {"temperature": [0.5, 1.0], "top_p": [0.8, 0.9]}
        best_params = reasoner.hyperparameter_search("example prompt", param_grid, num_trials=5)
        print(f"Best Parameters: {best_params}")
        ```

*   **`solve(query: str, batch_size: int = 8, plot_hist: bool = False) -> Tuple[str, int]`**

    *   **Purpose**: Solves the user query and returns the best answer and the number of tokens generated.
    *   **Parameters**:
        *   `query` (str): User query (e.g., prove a proposition).
        *   `batch_size` (int): Number of parameter samples per batch.
        *   `plot_hist` (bool): Whether to plot a token histogram.
    *   **Returns**: Tuple containing the best answer string and the cumulative number of tokens generated.
    *   **Example**:

        ```python
        answer, token_count = reasoner.solve("Prove that there is no largest prime number.", batch_size=8, plot_hist=True)
        print(f"Answer: {answer}, Token Count: {token_count}")
        ```

*   **`predict(query: str, **kwargs) -> Dict[str, Any]`**

    *   **Purpose**: LangChain calling interface, takes a query as input and returns a dictionary containing the answer and detailed statistics.
    *   **Parameters**:
        *   `query` (str): User query string.
        *   `kwargs`: Optional parameters (e.g., batch_size, plot_hist).
    *   **Returns**: Dictionary containing the answer, token usage, run statistics, and mathematical metrics.
    *   **Example**:

        ```python
        output = reasoner.predict("What is the capital of France?", batch_size=16)
        print(json.dumps(output, indent=4))
        ```

*   **`detailed_report() -> None`**

    *   **Purpose**: Outputs a detailed report including generation parameters, run statistics, mathematical metrics, and hyperparameter suggestions.
    *   **Example**:

        ```python
        reasoner.detailed_report()
        ```

*   **`run_example() -> None`**

    *   **Purpose**: Example method to demonstrate how to call the class for reasoning and output the final results and detailed report.
    *   **Example**:

        ```python
        reasoner.run_example()
        ```

### 5. Usage Examples

#### 5.1. Basic Usage

```python
from o3_reasoning_framework import o3

# Initialize the reasoner with a system prompt
system_prompt = "You are an expert reasoning model."
reasoner = o3(system_prompt=system_prompt, enable_tda=True, save_results=True)

# Solve a query
query = "Prove the Pythagorean theorem."
answer, token_count = reasoner.solve(query, batch_size=8, plot_hist=True)

# Print the results
print(f"Answer: {answer}")
print(f"Token Count: {token_count}")

# Generate and print a detailed report
reasoner.detailed_report()
```

#### 5.2. Hyperparameter Optimization

```python
from o3_reasoning_framework import o3

# Initialize the reasoner
reasoner = o3()

# Define the parameter grid
param_grid = {
    "temperature": [0.1, 0.5, 1.0],
    "top_p": [0.7, 0.9, 0.95]
}

# Perform hyperparameter search
best_temperature, best_top_p = reasoner.hyperparameter_search(
    prompt="Solve this mathematical problem.",
    param_grid=param_grid,
    num_trials=10
)

# Print the best parameters
print(f"Best Temperature: {best_temperature}")
print(f"Best Top_P: {best_top_p}")
```

### 6. Advanced Topics

*   **TDA Integration**: The framework uses the `gudhi` library for topological data analysis. TDA helps in refining the clustering of generated answers by identifying and filtering out noise clusters, leading to more accurate answer selection.
*   **Statistical Validation**: The framework employs statistical tests such as the Kolmogorov-Smirnov test and Kullback-Leibler divergence to ensure the generated answers are diverse and relevant to the input prompt.
*   **Customization**: Users can customize the framework by modifying the system prompt, adjusting the TDA persistence threshold, and fine-tuning the hyperparameter search space.

### 7. Troubleshooting

*   **Issue**: `gudhi` library not found.
    *   **Solution**: Install the `gudhi` library using pip: `pip install gudhi`.
*   **Issue**: Model loading fails.
    *   **Solution**: Ensure that the necessary model checkpoints are available and that the device (CPU/CUDA) is correctly configured.
*   **Issue**: No valid answers generated.
    *   **Solution**: Try adjusting the `temperature` and `top_p` parameters, or modify the system prompt to guide the model better.

### 8. Contributing

Contributions to the `o3` Reasoning Framework are welcome! Please submit pull requests with detailed descriptions of the changes.

### 9. License

[Specify the license here, e.g., MIT License]

### 10. Contact

For questions and support, please contact [Your Email Address].

This Wiki provides a comprehensive overview of the `o3` Reasoning Framework, including its architecture, functionalities, and usage. It is designed to help both developers and users understand and utilize the framework effectively.  I have added specific examples to make the wiki more practical and user-friendly.  Remember to replace placeholders like "[Your Email Address]" and "[Specify the license here, e.g., MIT License]" with the actual information.  Also, consider adding more detailed explanations and diagrams where necessary to further enhance the wiki's clarity.