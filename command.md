```shell
python trainer.py --data config/data/mind.yaml --model config/model/naml.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove.yaml
python trainer.py --data config/data/mind.yaml --model config/model/lstur.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove.yaml
python trainer.py --data config/data/mind.yaml --model config/model/nrms.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove.yaml
python trainer.py --data config/data/mind.yaml --model config/model/miner.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove.yaml
# python trainer.py --data config/data/mind.yaml --model config/model/miner.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove.yaml --embed_entity_description config/embed/entity_description.yaml --embed_entity_relation config/embed/entity_relation.yaml
python trainer.py --data config/data/mind.yaml --model config/model/miner.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove_and_entity.yaml
python trainer.py --data config/data/mind-entity.yaml --model config/model/miner_entity.yaml --hidden_size 256 --lr 0.001 --batch_size 64 --item_page_size 0 --embed config/embed/glove_and_entity.yaml
```