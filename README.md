### Install
```bash
conda env create -f magiclab_deploy.yaml -n magiclab_deploy
conda activate magiclab_deploy
pip install torch==2.9.1+cu130 torchvision==0.24.1+cu130 torchaudio==2.9.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

### Run

prepare environment variables:
```
export PYTHONPATH=/opt/magic_robotics/magic_z1_sdk/lib:$PYTHONPATH
export LD_LIBRARY_PATH=/opt/magic_robotics/magic_z1_sdk/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD
export PYTHONPATH=/home/sean/ws_small/magicbot-z1_sdk/lib/x86_64:$PYTHONPATH
export LD_LIBRARY_PATH=/home/sean/ws_small/magicbot-z1_sdk/lib/x86_64:$LD_LIBRARY_PATH
```

Run deployment:
```bash
python deploy_real_z1.py --config=z1_12dof.yaml
```

Packages to install for keyboard control:
`sudo python -m pip install absl-py keyboard `

Test command input program (in another terminal):
```bash
python gamepad_reader_btp.py
```
