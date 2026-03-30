# Test Workspace

A repository for testing object recognition model for JapanOpen 2026 RoboCup@Home League

## 🚀 Quick Setup (Ubuntu)

1. **Clone & Venv**:
   ```bash
   git clone https://github.com/cronenberg64/test_ws.git
   cd test_ws
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

3. **Configure**:
   ```bash
   cp .env.template .env
   ```

## 🛠 Running Standalone Test

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src/person_perception
python3 -m person_perception.nodes.vision_node
```

For detailed instructions on testing and object categories, see [setup_instructions.md](./setup_instructions.md).
