import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer


class DataPreparation:
    """
    PLEx-B Layer 1: Persiapan Data
    Menangani pembersihan data, scaling, dan deteksi outlier
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')

    def load_data(self, filepath):
        try:
            df = pd.read_csv(filepath)
            return df
        except Exception as e:
            raise Exception(f"Error memuat data: {str(e)}")

    def check_data_quality(self, df):
        quality_metrics = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': int(df.isnull().sum().sum()),
            'missing_percentage': float((df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100),
            'duplicates': int(df.duplicated().sum()),
            'column_types': {k: str(v) for k, v in df.dtypes.to_dict().items()}
        }

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        quality_metrics['variance'] = {k: float(v) for k, v in df[numeric_cols].std().to_dict().items()}

        return quality_metrics

    def clean_data(self, df, feature_cols):
        df_clean = df.drop_duplicates()

        if df_clean[feature_cols].isnull().any().any():
            df_clean = df_clean.copy()
            df_clean[feature_cols] = self.imputer.fit_transform(df_clean[feature_cols])

        return df_clean

    def detect_outliers(self, df, feature_cols):
        Q1 = df[feature_cols].quantile(0.25)
        Q3 = df[feature_cols].quantile(0.75)
        IQR = Q3 - Q1

        outliers = ((df[feature_cols] < (Q1 - 1.5 * IQR)) |
                    (df[feature_cols] > (Q3 + 1.5 * IQR))).any(axis=1)

        return outliers

    def scale_features(self, df, feature_cols):
        df_scaled = df.copy()
        df_scaled[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        return df_scaled

    def prepare_data(self, filepath, feature_cols):
        df = self.load_data(filepath)
        quality_metrics = self.check_data_quality(df)
        df_clean = self.clean_data(df, feature_cols)
        outliers = self.detect_outliers(df_clean, feature_cols)
        outlier_count = outliers.sum()
        df_scaled = self.scale_features(df_clean, feature_cols)

        return {
            'data': df_scaled,
            'original_data': df_clean,
            'quality_metrics': quality_metrics,
            'outliers': outliers,
            'outlier_count': int(outlier_count),
            'total_rows': len(df_scaled)
        }
