### Validation Results

#### **ConvLSTM Validation Results**
We evaluated spatial and non-spatial ConvLSTM models for different hour accumulated precipitation prediction across 159 Georgia counties using three random seeds (42, 123, and 456). Both architectures were trained for five epochs under the same data split, sampling stride, and optimization settings. The spatial ConvLSTM achieved lower RMSE across all evaluated horizons. Paired block-bootstrap comparisons supported improvements for H1 and H3, while the H6 improvement was not statistically significant.