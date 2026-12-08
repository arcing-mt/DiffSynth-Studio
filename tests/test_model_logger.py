import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import torch

from diffsynth.diffusion.logger import ModelLogger, OptimizerLossCSV


class ModelLoggerTests(unittest.TestCase):
    def test_optimizer_loss_averages_ranks_and_resets_skipped_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = OptimizerLossCSV(directory)
            accelerator = Mock(is_main_process=True)
            video, audio = torch.tensor(2.), torch.tensor(3.)
            for _ in range(2):
                logger.accumulate((video, audio), video + audio)
            accelerator.reduce.return_value = torch.tensor([14., 18., 32., 4.])
            logger.finish_window(accelerator, step=1, skipped=False)
            torch.testing.assert_close(accelerator.reduce.call_args.args[0], torch.tensor([4., 6., 10., 2.]))
            self.assertEqual(accelerator.reduce.call_args.kwargs["reduction"], "sum")
            logger.accumulate((video, audio), video + audio)
            logger.finish_window(accelerator, step=2, skipped=True)
            accelerator.reduce.assert_called_once()
            logger.accumulate((audio, audio), audio + audio)
            accelerator.reduce.side_effect = lambda x, reduction: x
            logger.finish_window(accelerator, step=2, skipped=False)
            with open(Path(directory) / "optimizer_loss.csv", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[1:], [["1", "4", "3.5", "4.5", "8.0"], ["2", "1", "3.0", "3.0", "6.0"]])

    def test_disabled_preserves_save_barrier_without_gathering_on_every_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            for main_process in (True, False):
                for save_steps in (None, 1, 2, 0, -1):
                    with self.subTest(main_process=main_process, save_steps=save_steps):
                        accelerator = Mock(is_main_process=main_process)
                        accelerator.get_state_dict.side_effect = AssertionError("gathered disabled checkpoint")
                        output = Path(directory) / "unused"
                        logger = ModelLogger(str(output), disable_model_save=True)
                        model = Mock()
                        for _ in range(3):
                            logger.on_step_end(accelerator, model, save_steps)
                        accelerator.wait_for_everyone.assert_not_called()
                        logger.on_epoch_end(accelerator, model, 0)
                        accelerator.wait_for_everyone.assert_called_once_with()
                        logger.on_training_end(accelerator, model, save_steps)
                        accelerator.wait_for_everyone.assert_called_once_with()
                        logger.save_model(accelerator, model, "manual.safetensors")
                        self.assertEqual(logger.num_steps, 3)
                        self.assertEqual(accelerator.wait_for_everyone.call_count, 2)
                        accelerator.get_state_dict.assert_not_called()
                        accelerator.unwrap_model.assert_not_called()
                        accelerator.save.assert_not_called()
                        self.assertFalse(output.exists())

    def test_disabled_saving_keeps_loss_logging_and_closes_loggers(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = ModelLogger(directory, enable_csv_log=True, disable_model_save=True)
            accelerator = Mock(is_main_process=True)
            model = Mock()
            for value in (0.5, 0.25):
                logger.on_step_end(accelerator, model, 1, loss=torch.tensor(value))
            logger.on_training_end(accelerator, model, 1)
            self.assertTrue(logger.loggers[0].file.closed)
            with open(Path(directory) / "loss.csv", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["step"] for row in rows], ["1", "2"])
            self.assertEqual([float(row["value"]) for row in rows], [0.5, 0.25])
            accelerator.save.assert_not_called()

    def test_default_still_saves_periodic_final_and_epoch_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock()
            state = {"weight": torch.ones(1)}
            model.export_trainable_state_dict.return_value = state
            accelerator = Mock(is_main_process=True)
            accelerator.get_state_dict.return_value = state
            accelerator.unwrap_model.return_value = model
            logger = ModelLogger(directory)
            for _ in range(3):
                logger.on_step_end(accelerator, model, 2)
            logger.on_training_end(accelerator, model, 2)
            logger.on_epoch_end(accelerator, model, 0)
            paths = [Path(call.args[1]).name for call in accelerator.save.call_args_list]
            self.assertEqual(paths, ["step-2.safetensors", "step-3.safetensors", "epoch-0.safetensors"])
            self.assertEqual(accelerator.get_state_dict.call_count, 3)
            self.assertEqual(accelerator.wait_for_everyone.call_count, 3)


if __name__ == "__main__":
    unittest.main()
