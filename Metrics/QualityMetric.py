import logging
import pandas as pd
from sdmetrics.reports.single_table import QualityReport
from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types
from sdv.metadata import SingleTableMetadata

logging.getLogger('sdv.metadata.single_table').setLevel(logging.WARNING)

class QualityMetric(BaseMetric):

    def __init__(self, return_details: bool = False):
        super().__init__()
        self.return_details = return_details

    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data=original)
        for col, t in types.items():
            metadata.update_column(
                column_name=col,
                sdtype=("categorical" if t == Types.CATEGORY else "numerical"),
            )
        metadata.validate()

        # Generate quality report
        try:
            qual_report = QualityReport()
            qual_report.real_correlation_threshold = 0
            qual_report.real_association_threshold = 0
            qual_report.generate(original, synthetic, metadata=metadata.to_dict(), verbose=False)
            
            # Get quality properties
            quality_properties = qual_report.get_properties()
            shape_score = quality_properties[quality_properties['Property'] == 'Column Shapes']['Score'].item()
            trend_score = quality_properties[quality_properties['Property'] == 'Column Pair Trends']['Score'].item()

            result = {
                'column_avg': shape_score,
                'pair_avg': trend_score
            }

            if self.return_details:
                details_shape = qual_report.get_details('Column Shapes')
                for _, row in details_shape.iterrows():
                    col_name = row['Column']
                    try:
                        result[f'{col_name}'] = float(row['Score'])
                    except (TypeError, ValueError):
                        result[f'{col_name}'] = float('nan')

                details_trend = qual_report.get_details('Column Pair Trends')
                for _, row in details_trend.iterrows():
                    col_name_1 = row['Column 1']
                    col_name_2 = row['Column 2']
                    try:
                        result[f'{col_name_1}_{col_name_2}'] = float(row['Score'])
                    except (TypeError, ValueError):
                        result[f'{col_name_1}_{col_name_2}'] = float('nan')
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating QualityReport: {str(e)}")
            raise
