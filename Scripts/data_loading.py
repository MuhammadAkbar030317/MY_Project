import os
import sys
sys.path.append(r"C:/Users/User/Desktop/AI_Projects/Project_06/Source")
from data_loader import WebScraper

scraper = WebScraper()
scraper.run(pages=30)
scraper.save()
