import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Iris Dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

print("Iris Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Set Plot Style and Color Palette
sns.set_style("whitegrid")
sns.set_palette("Set2")

# 1. Bar Chart
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="species", y="petal_length")
plt.title("Average Petal Length by Species")
plt.xlabel("Flower Species")
plt.ylabel("Average Petal Length")
plt.tight_layout()
plt.savefig("bar_chart.png")
plt.show()

# 2. Scatter Plot
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="sepal_length",
    y="petal_length",
    hue="species",
    palette="Set1"
)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.savefig("scatter_plot.png")
plt.show()

# 3. Histograms
df.hist(figsize=(10, 7), bins=15, edgecolor="black")
plt.suptitle("Distribution of Iris Measurements")
plt.tight_layout()
plt.savefig("histograms.png")
plt.show()

# 4. Box Plot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="species", y="petal_length", palette="Set2")
plt.title("Petal Length Distribution by Species")
plt.xlabel("Flower Species")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.savefig("box_plot.png")
plt.show()

# 5. Correlation Matrix
correlation = df.select_dtypes(include="number").corr()

print("\nCorrelation Matrix:")
print(correlation)

# 6. Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Iris Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nProject 02 Completed Successfully!")