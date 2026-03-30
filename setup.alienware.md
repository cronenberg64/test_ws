**Repo Setup: Person Perception**

**1. Clone the Repo**
`git clone https://github.com/cronenberg64/test_ws.git`
`cd test_ws`

**2. Setup Virtual Environment**
`python3 -m venv venv`
`source venv/bin/activate`
`pip install -r requirements.txt`

**3. Install GPU Support (RTX 3050 Ti / Alienware)**
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

**4. Configure Environment**
`cp .env.template .env`
*(Open .env and check if CAMERA_ID needs to be changed)*

**5. How to Run (Standalone Mode)**
`export PYTHONPATH=$PYTHONPATH:$(pwd)/src/person_perception`
`python3 -m person_perception.nodes.vision_node`
run both at the same time in a single line

---
**What to Test:**
1. **Person Tracking**: Stand in front of the camera. It should find you (green box) and label your shirt color (e.g., `Blue_Shirt`).
2. **Object Detection**: Type objects from [config/objects.yaml](cci:7://file:///d:/programming_projects/test_ws/src/person_perception/config/objects.yaml:0:0-0:0) into the terminal prompt.
   *   *Try entering:* `cup, bottle, notebook`
   *   The system will use GroundingDINO + SAM 2 to show high-precision masks for those items.
3. **Categories to Verify**: Tableware, Cutlery, Containers, Books, Bags, Pourable, and Fragile objects.
