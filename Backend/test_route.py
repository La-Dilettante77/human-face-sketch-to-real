import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

from flask import Flask
from flask_restful import Api, Resource

app = Flask(__name__)
api = Api(app)

class TestResource(Resource):
    def get(self):
        return {"status": "ok"}

api.add_resource(TestResource, '/api/test')

@app.route('/')
def index():
    return 'hello from root'

print('Registered routes:')
for rule in app.url_map.iter_rules():
    print(f'  {rule.rule} -> {rule.endpoint} ({rule.methods})')
