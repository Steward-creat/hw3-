HW3-4 Bonus: Rainbow-lite DQN for Random Mode GridWorld

新增內容：
1. Double DQN target
2. Dueling DQN architecture
3. Prioritized Experience Replay (PER)
4. N-step return
5. Huber loss + importance-sampling weights
6. 可搭配 gradient clipping、learning rate scheduler、reward clipping

注意：
這是 Rainbow-lite / Rainbow-inspired DQN。
完整 Rainbow DQN 也包含 Distributional DQN 與 NoisyNet，本版本沒有實作這兩個元件。
報告中建議寫 Rainbow-lite DQN，比較準確。

覆蓋檔案：
- agents.py
- replay_buffer.py
- train.py

建議先備份原本檔案：
cp agents.py agents_backup.py
cp replay_buffer.py replay_buffer_backup.py
cp train.py train_backup.py

把這三個檔案放到 hw3_dqn_project/ 後，執行：
python train.py --mode random --agent rainbow --episodes 500 --grad_clip 1.0 --lr_scheduler --reward_clip --results_dir hw3-4 --checkpoint_dir checkpoints

如果想訓練久一點：
python train.py --mode random --agent rainbow --episodes 1000 --grad_clip 1.0 --lr_scheduler --reward_clip --results_dir hw3-4 --checkpoint_dir checkpoints

輸出圖檔會在 hw3-4/：
- random_rainbow_reward.png
- random_rainbow_loss.png
- random_rainbow_success_rate.png
- random_rainbow_epsilon.png
- random_rainbow_lr.png
- random_rainbow_policy.png
- random_rainbow_history.json

報告比較方式：
拿 HW3-3 的 random_lightning 結果與 HW3-4 random_rainbow 結果比較：
- reward 是否更高或更穩
- success rate 是否高於 HW3-3 的 0.74
- loss 是否更穩
- policy 是否合理
