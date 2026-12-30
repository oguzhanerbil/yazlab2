"""
Tüm zorunlu görselleri ve özet tabloları results/*.json dosyalarından yeniden üretir.
(Eski sürüm grafikleri ayrı ve kısaltılmış bir eğitimle çiziyordu; artık grafikler
gerçek deney koşusunun kendisinden üretilir.)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.report_builder import build_report  # noqa: E402

if __name__ == "__main__":
    build_report()
